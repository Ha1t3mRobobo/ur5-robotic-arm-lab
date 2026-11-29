"""Real bridge: ROS 2 <-> commander UI.  (imports rclpy, so it only works inside a sourced ROS environment)

Reads  : /joint_states, /robot_description, /detected_objects, /camera/color/image_raw,
         /camera/depth/image_raw, /camera/color/camera_info, TF (world <- camera_optical_frame)
Calls  : ArmCommander (MoveGroup / Cartesian path / controllers) in a worker thread, and /compute_ik
The depth cloud shown in the UI is built here from depth + colour + intrinsics (same maths as the
object detector), so it does not need the PointCloud2 topic.
"""
import threading
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration as DurationMsg
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetPositionIK
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3DArray

import ui_geometry as geo
from arm_commander import ARM_GROUP, BASE_FRAME, TIP_LINK, ArmCommander, make_pose
from ui_bridge import BridgeBase

CAMERA_FRAME = "camera_optical_frame"
CLOUD_STRIDE = 4          # 640x480 / 4 -> ~19k points
CLOUD_HZ = 2.0


def image_to_numpy(msg: Image):
    """sensor_msgs/Image -> numpy (rgb8/bgr8 -> RGB uint8, 32FC1 / 16UC1 -> metres float)."""
    h, w, enc = msg.height, msg.width, msg.encoding
    if enc in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3)
        return a[..., ::-1].copy() if enc == "bgr8" else a.copy()
    if enc == "32FC1":
        return np.frombuffer(msg.data, np.float32).reshape(h, msg.step // 4)[:, :w].copy()
    if enc == "16UC1":
        return (np.frombuffer(msg.data, np.uint16).reshape(h, msg.step // 2)[:, :w] / 1000.0).astype(np.float32)
    raise ValueError(f"unsupported image encoding {enc}")


class UiNode(Node):
    """Subscriptions + TF + cloud building; spun in its own thread."""

    def __init__(self, ik_result_cb):
        super().__init__("commander_ui", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.lock = threading.Lock()
        self.ik_result_cb = ik_result_cb
        self.urdf = None
        self.joints, self.jseq, self.jtime = {}, 0, None
        self.dets, self.dseq, self.dtime = [], 0, None
        self.color, self.cseq, self.depth, self.K = None, 0, None, None
        self.T_wc, self.T_time = None, 0.0
        self.cloud, self.cloud_seq = None, 0
        self._last_color_stamp = None

        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/robot_description", self._on_urdf, latched)
        self.create_subscription(JointState, "/joint_states", self._on_js, qos_profile_sensor_data)
        self.create_subscription(Detection3DArray, "/detected_objects", self._on_det, 10)
        self.create_subscription(Image, "/camera/color/image_raw", self._on_color, qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/depth/image_raw", self._on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, "/camera/color/camera_info", self._on_info, qos_profile_sensor_data)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0 / CLOUD_HZ, self._build_cloud)
        self.ik_client = self.create_client(GetPositionIK, "/compute_ik")

    # ------------------------------------------------------------------ callbacks
    def _on_urdf(self, msg):
        with self.lock:
            self.urdf = msg.data

    def _on_js(self, msg):
        with self.lock:
            for n, p in zip(msg.name, msg.position):
                self.joints[n] = p
            self.jseq += 1
            self.jtime = time.time()

    def _on_det(self, msg):
        dets = []
        for d in msg.detections:
            c, q, sz = d.bbox.center, d.bbox.center.orientation, d.bbox.size
            name = d.id or (d.results[0].hypothesis.class_id if d.results else "object")
            dets.append(dict(name=name, center=(c.position.x, c.position.y, c.position.z),
                             size=(sz.x, sz.y, sz.z), yaw=geo.quat_to_yaw(q.x, q.y, q.z, q.w)))
        with self.lock:
            self.dets, self.dseq, self.dtime = dets, self.dseq + 1, time.time()

    def _on_color(self, msg):
        try:
            img = image_to_numpy(msg)
        except ValueError:
            return
        with self.lock:
            self.color, self.cseq = img, self.cseq + 1

    def _on_depth(self, msg):
        try:
            img = image_to_numpy(msg)
        except ValueError:
            return
        with self.lock:
            self.depth = img

    def _on_info(self, msg):
        with self.lock:
            if self.K is None:
                self.K = list(msg.k)

    # ------------------------------------------------------------------ TF + cloud
    def camera_T(self):
        """world <- camera_optical_frame (4x4), refreshed every few seconds (the camera is fixed)."""
        if self.T_wc is not None and time.time() - self.T_time < 5.0:
            return self.T_wc
        try:
            tf = self.tf_buffer.lookup_transform(BASE_FRAME, CAMERA_FRAME, Time())
        except Exception:                                          # noqa: BLE001
            return self.T_wc
        t, q = tf.transform.translation, tf.transform.rotation
        T = np.eye(4)
        T[:3, :3] = geo.quat_to_R(q.x, q.y, q.z, q.w)
        T[:3, 3] = (t.x, t.y, t.z)
        self.T_wc, self.T_time = T, time.time()
        return T

    def _build_cloud(self):
        with self.lock:
            depth, color, K = self.depth, self.color, self.K
        T = self.camera_T()
        if depth is None or K is None or T is None:
            return
        pts, uv = geo.depth_to_points(depth, K, stride=CLOUD_STRIDE)
        if len(pts) == 0:
            return
        pw = geo.transform_points(T, pts)
        keep = (pw[:, 2] > -0.03) & (pw[:, 2] < 0.7) & (np.abs(pw[:, 1]) < 0.6) & (pw[:, 0] > -0.1) & (pw[:, 0] < 1.0)
        rgb = None
        if color is not None and color.shape[:2] == depth.shape:
            rgb = color[uv[keep, 1], uv[keep, 0]] / 255.0
        with self.lock:
            self.cloud, self.cloud_seq = (pw[keep], rgb), self.cloud_seq + 1

    # ------------------------------------------------------------------ IK
    def request_ik(self, rid, x, y, z, yaw):
        if not self.ik_client.service_is_ready():
            return
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name, r.ik_link_name, r.avoid_collisions = ARM_GROUP, TIP_LINK, True
        r.timeout = DurationMsg(sec=0, nanosec=300_000_000)
        r.pose_stamped.header.frame_id = BASE_FRAME
        r.pose_stamped.pose = make_pose(x, y, z, 0.0, np.pi / 2, yaw)
        js = JointState()
        with self.lock:
            js.name, js.position = list(self.joints.keys()), [float(v) for v in self.joints.values()]
        r.robot_state = RobotState(joint_state=js)
        fut = self.ik_client.call_async(req)
        fut.add_done_callback(lambda f: self.ik_result_cb(rid, f.result() is not None and f.result().error_code.val == 1))


class RosBridge(BridgeBase):
    def __init__(self, speed=0.3):
        super().__init__()
        self._speed = speed
        self._busy = False
        self._busy_lock = threading.Lock()

    def start(self):
        if not rclpy.ok():
            rclpy.init()
        self.node = UiNode(lambda rid, ok: self.ik_result.emit(rid, ok))
        self.cmd = ArmCommander(speed=self._speed)             # spun by the global executor, in the worker thread only
        self.exec = SingleThreadedExecutor()
        self.exec.add_node(self.node)
        self.thread = threading.Thread(target=self.exec.spin, daemon=True)
        self.thread.start()

    def shutdown(self):
        try:
            self.cmd.cancel()
            self.exec.shutdown()
            self.node.destroy_node()
            self.cmd.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()

    def snapshot(self):
        n = self.node
        now = time.time()
        with n.lock:
            s = self.empty_snapshot()
            s.update(urdf=n.urdf, resolver=_ament_resolver, joints=dict(n.joints), joint_seq=n.jseq,
                     joint_age=None if n.jtime is None else now - n.jtime,
                     detections=n.dets, det_seq=n.dseq, det_age=None if n.dtime is None else now - n.dtime,
                     color=n.color, color_seq=n.cseq, depth=n.depth, K=n.K, T_wc=n.T_wc,
                     cloud=n.cloud, cloud_seq=n.cloud_seq, busy=self._busy)
        s["move_group"] = self.cmd._move.server_is_ready()
        return s

    # ------------------------------------------------------------------ commands (worker thread)
    def _run(self, label, fn):
        with self._busy_lock:
            if self._busy:
                self.log.emit("busy: wait for the current motion to finish (or press STOP)")
                return
            self._busy = True
        self.busy_changed.emit(True)

        def work():
            ok, err = False, ""
            try:
                ok = bool(fn())
            except Exception as e:                                 # noqa: BLE001
                err = f" ({e})"
            finally:
                self._busy = False
                self.busy_changed.emit(False)
                self.command_done.emit(ok, label + err)
        threading.Thread(target=work, daemon=True).start()

    def move_to(self, x, y, z, yaw, linear, speed):
        def go():
            self.cmd.speed = speed
            return self.cmd.move_to_pose(x, y, z, 0.0, np.pi / 2, yaw, linear=linear)
        self._run(f"move to ({x:.3f}, {y:.3f}, {z:.3f}){' [linear]' if linear else ''}", go)

    def go_home(self, speed):
        self._run("home", self.cmd.go_home)

    def set_gripper(self, angle, speed):
        self._run(f"gripper -> {angle:.3f} rad", lambda: self.cmd.set_gripper(angle))

    def stop(self):
        self.cmd.cancel()
        self.log.emit("STOP requested")

    def check_ik(self, rid, x, y, z, yaw):
        self.node.request_ik(rid, x, y, z, yaw)


def _ament_resolver(pkg):
    from ament_index_python.packages import get_package_share_directory
    return get_package_share_directory(pkg)
