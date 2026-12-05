#!/usr/bin/env python3
"""Small control panel for the end effector (the "ball" you drag in RViz) - real-time, no 3D view.

  ros2 run ur5_gazebo_moveit ee_jog_ui.py

Look at the robot in RViz / Gazebo; use this window to move the gripper tip.

* X / Y / Z / yaw sliders (or the -/+ buttons, hold them to keep jogging) set the TARGET of the tip.
* "Live follow" ON : the robot follows the target continuously while you move the sliders.
                     Every 50 ms the tip setpoint is advanced toward the target (speed-limited),
                     MoveIt's /compute_ik gives the joints (seeded with the last command, collision-aware),
                     and a short trajectory is streamed to the arm controller. No re-planning.
* JOINT mode (second tab): the same live follow / planned moves, but one slider per joint (limits from the URDF).
  Every streamed step is collision-checked with MoveIt (/check_state_validity: table, camera stand, self-collision),
  so you can reach any pose of the arm's reachable space, with any gripper orientation.
* "Live follow" OFF: sliders only set the target; "Go (planned)" runs a normal MoveIt plan + execute.
* Live follow needs the gripper to already point down (use "Ready pose" or "Go (planned)" once).
* The target is limited to the workspace box (WS_LO / WS_HI below, or --ws x0 y0 z0 x1 y1 z1).
* STOP (Esc) freezes the arm immediately.
* RECORD: saves plots (positions, velocities, accelerations, torques, tip trajectory, gripper, and - for live follow -
  command vs actual tracking) + CSV + summary into  ~/robotic_arm/experiments/pickandplace_demo/run_<date>[_name]/
  (see experiment_logger.py). Button events (live on/off, planned moves, gripper, STOP ...) are marked on the plots.
"""
import argparse
import math
import os
import sys
import threading
import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

try:                                                   # the window logic can be imported without ROS (tests)
    import rclpy
    from builtin_interfaces.msg import Duration as DurationMsg
    from moveit_msgs.msg import RobotState
    from moveit_msgs.srv import GetPositionFK, GetPositionIK, GetStateValidity
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from std_msgs.msg import String
    from rclpy.time import Time
    from sensor_msgs.msg import JointState
    from tf2_ros import Buffer, TransformListener
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    from vision_msgs.msg import Detection3DArray
    HAVE_ROS = True
except ImportError:                                    # pragma: no cover
    HAVE_ROS = False

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
try:
    from experiment_logger import ExperimentRecorder        # needs rclpy + numpy (+ matplotlib at save time)
    HAVE_LOGGER = True
except ImportError:                                         # pragma: no cover
    HAVE_LOGGER = False

# ---- things you may want to change ---------------------------------------------------------------------
WS_LO = (0.20, -0.40, 0.02)       # allowed region of the tip (robot frame, metres): x, y, z minimum
WS_HI = (0.70, 0.40, 0.40)        #                                                  x, y, z maximum
READY = (0.45, 0.0, 0.25, 0.0)    # "Ready pose": x, y, z, yaw  (gripper pointing down)
V_MAX = 0.30                      # tip speed at 100 % [m/s]
YAW_MAX = 1.5                     # yaw speed at 100 % [rad/s]
MAX_JOINT_JUMP = 0.35             # [rad] per 50 ms cycle; a bigger IK jump stops live mode (safety)
TICK = 0.05                       # control period [s]
GRIPPER_MAX = 0.804
EXPERIMENTS_DIR = "~/robotic_arm/experiments/pickandplace_demo"   # where RECORD saves its run folders
JOINT_VMAX = 1.2                  # joint speed at 100 % [rad/s] (joint mode)
JOINT_SHORT = ["pan", "lift", "elbow", "wrist 1", "wrist 2", "wrist 3"]
# ----------------------------------------------------------------------------------------------------------
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GRIPPER_JOINT = "robotiq_85_left_knuckle_joint"
ARM_TOPIC = "/arm_planning_group_controller/joint_trajectory"
GRIPPER_TOPIC = "/robotiq_85_gripper_planning_group_controller/joint_trajectory"
BASE_FRAME, TIP_LINK, ARM_GROUP = "world", "robotiq_85_tcp", "arm_planning_group"


# ===================================================================================== maths
def quat_to_R(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def top_down_R(yaw):
    """Tip frame with its x (approach) axis pointing down, rotated by yaw about the vertical."""
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])           # pitch +90 deg
    return Rz @ Ry


def R_to_quat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(R[i, i] - R[j, j] - R[k, k] + 1.0) * 2
    q = [0.0] * 4
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return tuple(q)


def yaw_of_top_down(R):
    return math.atan2(-R[0, 1], R[1, 1])


def top_down_error(R):
    """Angle [rad] between the tip orientation and the closest top-down orientation."""
    Rd = top_down_R(yaw_of_top_down(R))
    return math.acos(max(-1.0, min(1.0, (np.trace(Rd.T @ R) - 1) / 2)))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ===================================================================================== controller (no ROS, no Qt)
class JogController:
    """Turns "target tip pose" into a stream of small, speed-limited joint commands.

    backend interface:  state() -> dict(q, tcp, age, move_group, dets)
                        request_ik(xyz, yaw, seed_q, callback)   callback(solution dict | None)
                        publish_arm(q6, seconds)   publish_gripper(angle, seconds)   hold()
                        check_state(q_dict, callback)    callback(True | False | None)   (collision check)
                        joint_limits() -> {joint: (lo, hi)}
    """

    def __init__(self, backend, ws_lo=WS_LO, ws_hi=WS_HI):
        self.b = backend
        self.ws_lo, self.ws_hi = np.array(ws_lo, float), np.array(ws_hi, float)
        self.lock = threading.Lock()
        self.target = np.array([0.45, 0.0, 0.25])
        self.target_yaw = 0.0
        self.speed = 0.3
        self.live = False
        self.cmd = None                  # current setpoint (xyz, yaw) and last commanded joints
        self.cmd_yaw = 0.0
        self.q_cmd = None
        self.inflight = False
        self.status = ("info", "ready")
        self.fails = 0
        self.at_target = True
        self.mode = "cartesian"          # or "joint"
        self.joint_limits = {n: (-math.pi, math.pi) for n in ARM_JOINTS}
        self.target_q = {n: 0.0 for n in ARM_JOINTS}
        self.cmd_q = None

    # ------------------------------------------------------------ joint targets
    def set_target_q(self, name, value):
        lo, hi = self.joint_limits[name]
        with self.lock:
            self.target_q[name] = min(hi, max(lo, float(value)))

    def get_target_q(self):
        with self.lock:
            return dict(self.target_q)

    # ------------------------------------------------------------ target
    def clamp(self, xyz):
        return np.minimum(np.maximum(np.asarray(xyz, float), self.ws_lo), self.ws_hi)

    def set_target(self, xyz=None, yaw=None):
        with self.lock:
            if xyz is not None:
                self.target = self.clamp(xyz)
            if yaw is not None:
                self.target_yaw = wrap(float(yaw))

    def get_target(self):
        with self.lock:
            return self.target.copy(), self.target_yaw

    def sync(self):
        """targets := where the robot is now (joints and tip).  Returns False if nothing is known."""
        st = self.b.state()
        ok = False
        if all(n in st["q"] for n in ARM_JOINTS):
            with self.lock:
                self.target_q = {n: float(st["q"][n]) for n in ARM_JOINTS}
            ok = True
        if st["tcp"] is not None:
            T = st["tcp"]
            self.set_target(T[:3, 3], yaw_of_top_down(T[:3, :3]))
            ok = True
        if not ok:
            self.status = ("err", "robot state unknown (no joint_states / TF yet)")
        return ok

    # ------------------------------------------------------------ live mode
    def set_live(self, on, mode="cartesian"):
        if not on:
            self.live = False
            self.inflight = False
            self.status = ("info", "live follow off")
            return True, ""
        self.mode = mode
        st = self.b.state()
        if st["age"] is None or st["age"] > 0.5:
            return False, "no fresh /joint_states"
        if mode == "joint":
            if not all(n in st["q"] for n in ARM_JOINTS):
                return False, "arm joint states incomplete"
            self.sync()
            self.cmd_q = {n: float(st["q"][n]) for n in ARM_JOINTS}
            self.inflight, self.fails, self.live, self.at_target = False, 0, True, True
            self.status = ("ok", "live follow ON (joint mode)")
            return True, ""
        if st["tcp"] is None:
            return False, ("tip pose unknown - TF said: " + (st.get("tf_err") or "nothing yet")
                           + "  | /compute_fk gave no pose either")
        err = top_down_error(st["tcp"][:3, :3])
        if err > 0.25:
            return False, (f"gripper is not pointing down ({math.degrees(err):.0f}° off): "
                           "press 'Ready pose' (or 'Go (planned)') first")
        T = st["tcp"]
        self.sync()
        self.cmd = T[:3, 3].copy()
        self.cmd_yaw = yaw_of_top_down(T[:3, :3])
        self.q_cmd = {n: st["q"][n] for n in ARM_JOINTS if n in st["q"]}
        if len(self.q_cmd) != 6:
            return False, "arm joint states incomplete"
        self.inflight, self.fails, self.live = False, 0, True
        self.status = ("ok", "live follow ON")
        return True, ""

    def stop(self):
        self.live = False
        self.inflight = False
        self.b.hold()
        self.status = ("warn", "STOP")

    # ------------------------------------------------------------ cycle (called every TICK from the backend)
    def tick(self, dt=TICK):
        if not self.live or self.inflight:
            return
        st = self.b.state()
        if st["age"] is None or st["age"] > 0.5:
            self.status = ("err", "joint_states stale - live follow paused")
            return
        if self.mode == "joint":
            return self._tick_joint(dt, st)
        target, tyaw = self.get_target()
        d = target - self.cmd
        dist = float(np.linalg.norm(d))
        dyaw = wrap(tyaw - self.cmd_yaw)
        if dist < 1e-5 and abs(dyaw) < 1e-4:
            if not self.at_target:
                self.at_target = True
                self.status = ("ok", "at target")
            return
        self.at_target = False
        step = V_MAX * self.speed * dt
        new = target if dist <= step else self.cmd + d / dist * step
        ystep = YAW_MAX * self.speed * dt
        nyaw = self.cmd_yaw + max(-ystep, min(ystep, dyaw))
        self.inflight = True
        seed = dict(st["q"])
        seed.update(self.q_cmd)
        self.b.request_ik(new, nyaw, seed, lambda sol, n=new, y=nyaw: self._on_ik(sol, n, y))

    def _tick_joint(self, dt, st):
        tq = self.get_target_q()
        delta = {n: tq[n] - self.cmd_q[n] for n in ARM_JOINTS}
        m = max(abs(v) for v in delta.values())
        if m < 1e-4:
            if not self.at_target:
                self.at_target = True
                self.status = ("ok", "at target")
            return
        self.at_target = False
        k = min(1.0, JOINT_VMAX * self.speed * dt / m)          # all joints arrive together
        new = {n: self.cmd_q[n] + delta[n] * k for n in ARM_JOINTS}
        full = dict(st["q"])
        full.update(new)
        self.inflight = True
        self.b.check_state(full, lambda ok, n=new: self._on_valid(ok, n))

    def _on_valid(self, ok, new):
        self.inflight = False
        if not self.live or self.mode != "joint":
            return
        if ok is None:
            self.status = ("err", "collision check unavailable (is move_group running?) - not moving")
            return
        if not ok:
            self.status = ("warn", "blocked: that configuration would collide (table / camera stand / self) - move the target back")
            return
        dq = max(abs(new[n] - self.cmd_q[n]) for n in ARM_JOINTS)
        self.b.publish_arm([new[n] for n in ARM_JOINTS], max(0.1, dq / 1.5))
        self.cmd_q = new
        self.status = ("ok", "following (joint mode)")

    def _on_ik(self, sol, new, nyaw):
        self.inflight = False
        if not self.live:
            return
        if sol is None or any(n not in sol for n in ARM_JOINTS):
            self.fails += 1
            self.status = ("warn", "target not reachable (IK failed) - move it back")
            return
        dq = max(abs(sol[n] - self.q_cmd[n]) for n in ARM_JOINTS)
        if dq > MAX_JOINT_JUMP:
            self.stop()
            self.status = ("err", f"IK jumped {dq:.2f} rad in one step - live follow stopped for safety")
            return
        self.fails = 0
        self.b.publish_arm([sol[n] for n in ARM_JOINTS], max(0.1, dq / 1.5))
        self.cmd, self.cmd_yaw = np.asarray(new, float), nyaw
        self.q_cmd = {n: sol[n] for n in ARM_JOINTS}
        self.status = ("ok", "following")


# ===================================================================================== ROS backend
if HAVE_ROS:
    class JogNode(Node):
        def __init__(self):
            super().__init__("ee_jog_ui", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
            self.lock = threading.Lock()
            self.q, self.q_time, self.dets, self.det_time, self.det_seq = {}, None, [], None, 0
            self.create_subscription(JointState, "/joint_states", self._on_js, qos_profile_sensor_data)
            self.create_subscription(Detection3DArray, "/detected_objects", self._on_det, 10)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.arm_pub = self.create_publisher(JointTrajectory, ARM_TOPIC, 10)
            self.grip_pub = self.create_publisher(JointTrajectory, GRIPPER_TOPIC, 10)
            self.ik = self.create_client(GetPositionIK, "/compute_ik")
            self.fk = self.create_client(GetPositionFK, "/compute_fk")
            self.valid = self.create_client(GetStateValidity, "/check_state_validity")
            self.limits = {}
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, "/robot_description", self._on_urdf, latched)
            self.fk_T, self.fk_time, self._fk_busy, self.tf_err = None, 0.0, False, ""
            self.create_timer(0.1, self._poll_fk)

        def _poll_fk(self):
            """Fallback for the tip pose when TF does not have it: ask MoveIt (forward kinematics of the joint states)."""
            if self._fk_busy or not self.fk.service_is_ready():
                return
            with self.lock:
                q = dict(self.q)
            if not all(n in q for n in ARM_JOINTS):
                return
            req = GetPositionFK.Request()
            req.header.frame_id = BASE_FRAME
            req.fk_link_names = [TIP_LINK]
            js = JointState()
            js.name, js.position = list(q.keys()), [float(v) for v in q.values()]
            req.robot_state = RobotState(joint_state=js)
            self._fk_busy = True

            def done(f):
                self._fk_busy = False
                res = f.result()
                if res is None or res.error_code.val != 1 or not res.pose_stamped:
                    return
                p = res.pose_stamped[0].pose
                T = np.eye(4)
                T[:3, :3] = quat_to_R(p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w)
                T[:3, 3] = (p.position.x, p.position.y, p.position.z)
                self.fk_T, self.fk_time = T, time.time()
            self.fk.call_async(req).add_done_callback(done)

        def _on_urdf(self, msg):
            """Joint limits straight from the URDF the simulation uses."""
            import xml.etree.ElementTree as ET
            try:
                lim = {}
                for j in ET.fromstring(msg.data).findall("joint"):
                    l = j.find("limit")
                    if j.get("name") in ARM_JOINTS and l is not None and l.get("lower") is not None:
                        lim[j.get("name")] = (float(l.get("lower")), float(l.get("upper")))
                self.limits = lim
            except Exception as e:                           # noqa: BLE001
                self.get_logger().warn(f"could not parse joint limits from /robot_description: {e}")

        def _on_js(self, msg):
            with self.lock:
                for n, p in zip(msg.name, msg.position):
                    self.q[n] = p
                self.q_time = time.time()

        def _on_det(self, msg):
            dets = []
            for d in msg.detections:
                c, sz = d.bbox.center.position, d.bbox.size
                dets.append(dict(name=d.id or "object", center=(c.x, c.y, c.z), size=(sz.x, sz.y, sz.z)))
            with self.lock:
                self.dets, self.det_time, self.det_seq = dets, time.time(), self.det_seq + 1

    class RosBackend:
        def __init__(self, speed=0.3):
            if not rclpy.ok():
                rclpy.init()
            self.node = JogNode()
            from arm_commander import ArmCommander
            self.cmd = ArmCommander(speed=speed)             # used for planned moves / home (worker thread)
            self.controller = None
            self.exec = SingleThreadedExecutor()
            self.exec.add_node(self.node)
            self.node.create_timer(TICK, self._tick)
            threading.Thread(target=self.exec.spin, daemon=True).start()
            self.busy = False
            self.on_done = None                              # callback(ok, text) set by the window

        def _tick(self):
            if self.controller is not None:
                self.controller.tick(TICK)

        # ---- interface used by JogController / window
        def state(self):
            n = self.node
            with n.lock:
                q, age = dict(n.q), (None if n.q_time is None else time.time() - n.q_time)
                dets = list(n.dets) if (n.det_time and time.time() - n.det_time < 3.0) else []
            T, src = None, "none"
            try:
                tf = n.tf_buffer.lookup_transform(BASE_FRAME, TIP_LINK, Time())
                t, r = tf.transform.translation, tf.transform.rotation
                T = np.eye(4)
                T[:3, :3] = quat_to_R(r.x, r.y, r.z, r.w)
                T[:3, 3] = (t.x, t.y, t.z)
                src = "TF"
            except Exception as e:                           # noqa: BLE001
                n.tf_err = str(e)
            if T is None and n.fk_T is not None and time.time() - n.fk_time < 0.5:
                T, src = n.fk_T, "FK"                        # TF unavailable: tip pose from MoveIt's forward kinematics
            if T is None:
                n.get_logger().warn(f"tip pose unavailable: TF {BASE_FRAME} -> {TIP_LINK} failed ({n.tf_err}); "
                                    f"/compute_fk ready={n.fk.service_is_ready()}", throttle_duration_sec=3.0)
            return dict(q=q, tcp=T, tip_src=src, tf_err=n.tf_err, age=age, dets=dets, det_seq=n.det_seq, move_group=self.cmd._move.server_is_ready(),
                        ik_ready=n.ik.service_is_ready(), valid_ready=n.valid.service_is_ready(), busy=self.busy)

        def joint_limits(self):
            return dict(self.node.limits)

        def check_state(self, q_full, cb):
            """MoveIt collision/limit check of a full joint configuration. cb(True | False | None=unavailable)."""
            n = self.node
            if not n.valid.service_is_ready():
                cb(None)
                return
            req = GetStateValidity.Request()
            req.group_name = ARM_GROUP
            js = JointState()
            js.name, js.position = list(q_full.keys()), [float(v) for v in q_full.values()]
            req.robot_state = RobotState(joint_state=js)

            def done(f):
                res = f.result()
                cb(None if res is None else bool(res.valid))
            n.valid.call_async(req).add_done_callback(done)

        def request_ik(self, xyz, yaw, seed_q, cb):
            n = self.node
            if not n.ik.service_is_ready():
                cb(None)
                return
            req = GetPositionIK.Request()
            r = req.ik_request
            r.group_name, r.ik_link_name, r.avoid_collisions = ARM_GROUP, TIP_LINK, True
            r.timeout = DurationMsg(sec=0, nanosec=40_000_000)
            r.pose_stamped.header.frame_id = BASE_FRAME
            p = r.pose_stamped.pose
            p.position.x, p.position.y, p.position.z = (float(v) for v in xyz)
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = R_to_quat(top_down_R(yaw))
            js = JointState()
            js.name, js.position = list(seed_q.keys()), [float(v) for v in seed_q.values()]
            r.robot_state = RobotState(joint_state=js)

            def done(f):
                res = f.result()
                if res is None or res.error_code.val != 1:
                    cb(None)
                else:
                    cb(dict(zip(res.solution.joint_state.name, res.solution.joint_state.position)))
            n.ik.call_async(req).add_done_callback(done)

        def _traj(self, pub, names, pos, secs):
            m = JointTrajectory()
            m.joint_names = list(names)
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in pos]
            pt.time_from_start = DurationMsg(sec=int(secs), nanosec=int((secs % 1) * 1e9))
            m.points.append(pt)
            pub.publish(m)

        def publish_arm(self, q6, secs):
            self._traj(self.node.arm_pub, ARM_JOINTS, q6, secs)

        def publish_gripper(self, angle, secs=0.3):
            self._traj(self.node.grip_pub, [GRIPPER_JOINT], [max(0.0, min(GRIPPER_MAX, angle))], secs)

        def hold(self):
            st = self.state()
            if all(n in st["q"] for n in ARM_JOINTS):
                self.publish_arm([st["q"][n] for n in ARM_JOINTS], 0.3)
            self.cmd.cancel()

        # ---- planned motions (MoveIt) in a worker thread
        def _run(self, label, fn):
            if self.busy:
                return False
            self.busy = True

            def work():
                ok, err = False, ""
                try:
                    ok = bool(fn())
                except Exception as e:                       # noqa: BLE001
                    err = f" ({e})"
                self.busy = False
                if self.on_done:
                    self.on_done(ok, label + err)
            threading.Thread(target=work, daemon=True).start()
            return True

        def plan_move(self, xyz, yaw, speed, linear=False):
            def go():
                self.cmd.speed = speed
                return self.cmd.move_to_pose(float(xyz[0]), float(xyz[1]), float(xyz[2]), 0.0, math.pi / 2, yaw, linear=linear)
            return self._run(f"planned move to ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})", go)

        def plan_joints(self, q, speed):
            def go():
                self.cmd.speed = speed
                return self.cmd.move_to_joints(q)
            return self._run("planned joint move", go)

        def go_home(self):
            return self._run("home", self.cmd.go_home)

        def shutdown(self):
            try:
                self.cmd.cancel()
                self.exec.shutdown()
                self.node.destroy_node()
                self.cmd.destroy_node()
            finally:
                if rclpy.ok():
                    rclpy.shutdown()


# ===================================================================================== window
class ObjectTracker:
    """Makes the camera detections steady for the GUI.

    The detector publishes ~2 Hz, its list order can change, an object can drop out of a frame, and its centre jitters a
    few mm.  Here every object keeps a stable id, is remembered for HOLD seconds after it was last seen and its position is
    low-pass filtered, so the object list does not flicker and "Target = object" aims at a steady point.
    """
    HOLD = 3.0        # s an object stays in the list after its last detection
    MATCH = 0.05      # m: a detection closer than this to a known object of the same name is that object
    ALPHA = 0.4       # position filter (1 = no filtering)

    def __init__(self):
        self.items = []
        self._uid = 0

    def update(self, dets, now):
        used = set()
        for d in sorted(dets, key=lambda d: (d["name"], d["center"][1])):
            p = np.array(d["center"], float)
            best, best_d = None, self.MATCH
            for it in self.items:
                if it["name"] == d["name"] and it["uid"] not in used:
                    dist = float(np.linalg.norm(it["pos"] - p))
                    if dist < best_d:
                        best, best_d = it, dist
            if best is None:
                self._uid += 1
                best = dict(uid=self._uid, name=d["name"], pos=p, size=tuple(d["size"]), last=now)
                self.items.append(best)
            else:
                best["pos"] = (1 - self.ALPHA) * best["pos"] + self.ALPHA * p
                best["size"], best["last"] = tuple(d["size"]), now
            used.add(best["uid"])
        self.items = [it for it in self.items if now - it["last"] < self.HOLD]

    def listing(self):
        """[(uid, label)] sorted by name; a number is appended only when the same name is seen twice."""
        out, items = [], sorted(self.items, key=lambda it: (it["name"], it["uid"]))
        for it in items:
            same = [o for o in items if o["name"] == it["name"]]
            out.append((it["uid"], it["name"] if len(same) == 1 else f"{it['name']} #{same.index(it) + 1}"))
        return out

    def get(self, uid):
        for it in self.items:
            if it["uid"] == uid:
                return it
        return None


class AxisRow(QtCore.QObject):
    """label | - | slider | + | spinbox  (slider in integer 1/scale units)."""
    changed = QtCore.pyqtSignal(float)

    def __init__(self, name, lo, hi, val, scale, unit, decimals, step_fn):
        super().__init__()
        self.scale = scale
        self.label = QtWidgets.QLabel(name)
        self.label.setMinimumWidth(34)
        self.minus, self.plus = QtWidgets.QToolButton(), QtWidgets.QToolButton()
        for b, t in ((self.minus, "–"), (self.plus, "+")):
            b.setText(t)
            b.setAutoRepeat(True)
            b.setAutoRepeatDelay(300)
            b.setAutoRepeatInterval(70)
            b.setMinimumWidth(30)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.spin = QtWidgets.QDoubleSpinBox()
        self.spin.setDecimals(decimals)
        self.spin.setSuffix(unit)
        self.spin.setSingleStep(1.0 / scale)
        self.set_range(lo, hi)
        self.set_value(val)
        self.step_fn = step_fn
        self.slider.valueChanged.connect(lambda v: self._user(v / scale))
        self.spin.valueChanged.connect(self._user)
        self.minus.clicked.connect(lambda: self._user(self.spin.value() - self.step_fn()))
        self.plus.clicked.connect(lambda: self._user(self.spin.value() + self.step_fn()))

    def set_range(self, lo, hi):
        self.spin.setRange(lo, hi)
        self.slider.setRange(int(round(lo * self.scale)), int(round(hi * self.scale)))

    def set_value(self, v):                       # programmatic: no signal
        for w in (self.slider, self.spin):
            w.blockSignals(True)
        self.spin.setValue(v)
        self.slider.setValue(int(round(v * self.scale)))
        for w in (self.slider, self.spin):
            w.blockSignals(False)

    def _user(self, v):
        v = max(self.spin.minimum(), min(self.spin.maximum(), v))
        self.set_value(v)
        self.changed.emit(v)

    def add_to(self, grid, row):
        for c, w in enumerate((self.label, self.minus, self.slider, self.plus, self.spin)):
            grid.addWidget(w, row, c)
        grid.setColumnStretch(2, 1)


class MainWindow(QtWidgets.QMainWindow):
    saved = QtCore.pyqtSignal(str, str)                  # (run folder, summary text) - emitted when a recording is saved
    LEVEL = {"ok": "#43a047", "info": "#9e9e9e", "warn": "#fb8c00", "err": "#e53935"}

    def __init__(self, ctrl, backend, exp_dir=EXPERIMENTS_DIR):
        super().__init__()
        self.c, self.b = ctrl, backend
        self.exp_dir = exp_dir
        self.rec, self.rec_t0, self.last_run = None, 0.0, None
        self.setWindowTitle("End-effector jog")
        self.busy = False
        lo, hi = ctrl.ws_lo, ctrl.ws_hi
        root = QtWidgets.QWidget()
        scroll = QtWidgets.QScrollArea()                # the panel is tall: scroll on small screens
        scroll.setWidget(root)
        scroll.setWidgetResizable(True)
        self.setCentralWidget(scroll)
        self.resize(500, 900)
        lay = QtWidgets.QVBoxLayout(root)

        # ---- status
        self.leds = QtWidgets.QLabel()
        self.now_label = QtWidgets.QLabel("tip now: –")
        self.now_label.setStyleSheet("font-family: monospace;")
        self.status_label = QtWidgets.QLabel("")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.leds)
        lay.addWidget(self.now_label)

        # ---- target (two tabs: Cartesian tip / joints)
        g = QtWidgets.QGroupBox("Target")
        gl_ = QtWidgets.QVBoxLayout(g)
        self.tabs = QtWidgets.QTabWidget()
        gl_.addWidget(self.tabs)
        cart = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(cart)
        t, yaw = ctrl.get_target()
        self.step_combo = QtWidgets.QComboBox()
        self.step_combo.addItems(["1 mm", "5 mm", "1 cm", "5 cm"])
        self.step_combo.setCurrentIndex(2)
        step = lambda: (0.001, 0.005, 0.01, 0.05)[self.step_combo.currentIndex()]
        self.rows = [AxisRow(n, lo[i], hi[i], t[i], 1000, " m", 3, step) for i, n in enumerate("XYZ")]
        self.yaw_row = AxisRow("yaw", -180, 180, math.degrees(yaw), 1, " °", 0, lambda: 5.0)
        for i, r in enumerate(self.rows + [self.yaw_row]):
            r.add_to(grid, i)
        for i, r in enumerate(self.rows):
            r.changed.connect(lambda v, i=i: self._axis(i, v))
        self.yaw_row.changed.connect(lambda v: self.c.set_target(yaw=math.radians(v)))
        grid.addWidget(QtWidgets.QLabel("± step"), 4, 0)
        grid.addWidget(self.step_combo, 4, 2)
        self.err_label = QtWidgets.QLabel("")
        grid.addWidget(self.err_label, 4, 4)
        self.tabs.addTab(cart, "Cartesian (tip, gripper down)")

        jt = QtWidgets.QWidget()
        jg = QtWidgets.QGridLayout(jt)
        self.jstep_combo = QtWidgets.QComboBox()
        self.jstep_combo.addItems(["1 °", "5 °", "10 °", "30 °"])
        self.jstep_combo.setCurrentIndex(1)
        jstep = lambda: (1.0, 5.0, 10.0, 30.0)[self.jstep_combo.currentIndex()]
        tq = ctrl.get_target_q()
        self.joint_rows, self.joint_now = [], []
        for i, (n, short) in enumerate(zip(ARM_JOINTS, JOINT_SHORT)):
            jlo, jhi = ctrl.joint_limits[n]
            r = AxisRow(short, math.degrees(jlo), math.degrees(jhi), math.degrees(tq[n]), 10, " °", 1, jstep)
            r.label.setMinimumWidth(56)
            r.add_to(jg, i)
            nl = QtWidgets.QLabel("now –")
            nl.setMinimumWidth(78)
            nl.setStyleSheet("color:#888; font-family: monospace;")
            jg.addWidget(nl, i, 5)
            r.changed.connect(lambda v, n=n: self.c.set_target_q(n, math.radians(v)))
            self.joint_rows.append(r)
            self.joint_now.append(nl)
        jg.addWidget(QtWidgets.QLabel("± step"), 6, 0)
        jg.addWidget(self.jstep_combo, 6, 2)
        hint = QtWidgets.QLabel("limits from the URDF · every live step is collision-checked by MoveIt")
        hint.setStyleSheet("color:#888;")
        jg.addWidget(hint, 7, 0, 1, 6)
        self.tabs.addTab(jt, "Joints (any pose)")
        self.tabs.currentChanged.connect(self._tab_changed)
        self._limits_applied = False
        lay.addWidget(g)

        # ---- live / go
        self.live_box = QtWidgets.QCheckBox("Live follow  (real-time)")
        self.live_box.setStyleSheet("font-weight:bold; font-size:14px;")
        self.live_box.toggled.connect(self._live_toggled)
        self.b_sync = QtWidgets.QPushButton("Sync to robot")
        self.b_go = QtWidgets.QPushButton("Go (planned)")
        self.b_ready = QtWidgets.QPushButton("Ready pose")
        self.b_home = QtWidgets.QPushButton("Home")
        self.b_stop = QtWidgets.QPushButton("STOP  (Esc)")
        self.b_stop.setStyleSheet("background:#c62828; color:white; font-weight:bold; padding:8px;")
        self.b_sync.clicked.connect(self._sync)
        self.b_go.clicked.connect(self._go)
        self.b_ready.clicked.connect(self._ready)
        self.b_home.clicked.connect(self._home)
        self.b_stop.clicked.connect(self._stop)
        row = QtWidgets.QGridLayout()
        row.addWidget(self.live_box, 0, 0, 1, 3)
        row.addWidget(self.b_sync, 1, 0)
        row.addWidget(self.b_go, 1, 1)
        row.addWidget(self.b_ready, 1, 2)
        row.addWidget(self.b_home, 2, 0)
        row.addWidget(self.b_stop, 2, 1, 1, 2)
        lay.addLayout(row)
        lay.addWidget(self.status_label)

        # ---- speed
        sp = QtWidgets.QHBoxLayout()
        self.speed = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speed.setRange(5, 100)
        self.speed.setValue(30)
        self.speed_label = QtWidgets.QLabel()
        self.speed.valueChanged.connect(self._speed)
        sp.addWidget(QtWidgets.QLabel("speed"))
        sp.addWidget(self.speed, 1)
        sp.addWidget(self.speed_label)
        lay.addLayout(sp)
        self._speed(30)

        # ---- gripper
        gg = QtWidgets.QGroupBox("Gripper  (0 = open, 0.804 = closed)")
        gl = QtWidgets.QGridLayout(gg)
        self.grip = AxisRow("angle", 0.0, GRIPPER_MAX, 0.0, 1000, " rad", 3, lambda: 0.05)
        self.grip.add_to(gl, 0)
        self.grip.changed.connect(self._grip_changed)
        b_open, b_close = QtWidgets.QPushButton("Open"), QtWidgets.QPushButton("Close")
        b_open.clicked.connect(lambda: self._grip_set(0.0))
        b_close.clicked.connect(lambda: self._grip_set(GRIPPER_MAX))
        gl.addWidget(b_open, 1, 0, 1, 3)
        gl.addWidget(b_close, 1, 3, 1, 2)
        lay.addWidget(gg)
        self._grip_pending = None
        self._grip_timer = QtCore.QTimer(interval=50, timeout=self._grip_send)

        # ---- objects from the camera
        og = QtWidgets.QGroupBox("Objects seen by the camera")
        ov = QtWidgets.QVBoxLayout(og)
        ol = QtWidgets.QHBoxLayout()
        ov.addLayout(ol)
        self.obj_pos = QtWidgets.QLabel("no object seen")
        self.obj_pos.setStyleSheet("color:#888; font-family: monospace;")
        ov.addWidget(self.obj_pos)
        self.obj_combo = QtWidgets.QComboBox()
        self.obj_combo.setMinimumWidth(130)
        self.obj_lift = QtWidgets.QDoubleSpinBox()
        self.obj_lift.setRange(0.0, 0.4)
        self.obj_lift.setSingleStep(0.01)
        self.obj_lift.setDecimals(2)
        self.obj_lift.setValue(0.10)
        self.obj_lift.setPrefix("above ")
        self.obj_lift.setSuffix(" m")
        b_obj = QtWidgets.QPushButton("Target = object")
        b_obj.clicked.connect(self._to_object)
        ol.addWidget(self.obj_combo, 1)
        ol.addWidget(self.obj_lift)
        ol.addWidget(b_obj)
        lay.addWidget(og)
        self.tracker, self._obj_key, self._det_seq = ObjectTracker(), None, None

        # ---- recording
        rg = QtWidgets.QGroupBox("Recording  (plots + CSV of the run)")
        rl = QtWidgets.QGridLayout(rg)
        self.rec_btn = QtWidgets.QPushButton("●  Record")
        self.rec_btn.setStyleSheet("font-weight:bold; padding:6px;")
        self.rec_btn.clicked.connect(self._rec_toggle)
        self.rec_name = QtWidgets.QLineEdit()
        self.rec_name.setPlaceholderText("run name (optional)")
        self.rec_info = QtWidgets.QLabel("not recording")
        self.mark_edit = QtWidgets.QLineEdit()
        self.mark_edit.setPlaceholderText("marker text")
        b_mark = QtWidgets.QPushButton("Mark")
        b_mark.clicked.connect(lambda: self._mark(self.mark_edit.text().strip() or "mark", log=True))
        self.mark_edit.returnPressed.connect(b_mark.click)
        self.b_open_run = QtWidgets.QPushButton("Open folder")
        self.b_open_run.clicked.connect(self._open_folder)
        rl.addWidget(self.rec_btn, 0, 0)
        rl.addWidget(self.rec_name, 0, 1, 1, 2)
        rl.addWidget(self.rec_info, 1, 0, 1, 3)
        rl.addWidget(self.mark_edit, 2, 0, 1, 2)
        rl.addWidget(b_mark, 2, 2)
        rl.addWidget(self.b_open_run, 3, 0, 1, 3)
        lay.addWidget(rg)
        self.saved.connect(self._save_done)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(200)
        self.log.setFixedHeight(120)
        lay.addWidget(self.log)

        QtWidgets.QShortcut(QtGui.QKeySequence("Esc"), self, activated=self._stop)
        self.b.on_done = lambda ok, txt: QtCore.QMetaObject.invokeMethod(
            self, "_planned_done", QtCore.Qt.QueuedConnection, QtCore.Q_ARG(bool, ok), QtCore.Q_ARG(str, txt))
        self._timer = QtCore.QTimer(interval=50, timeout=self._refresh)
        self._timer.start()
        self.sync_at_start = QtCore.QTimer(singleShot=True, interval=1500, timeout=self._sync_silent)
        self.sync_at_start.start()

    # ------------------------------------------------------------------ helpers
    def _log(self, text):
        self.log.appendPlainText(time.strftime("%H:%M:%S  ") + text)

    def _show_target(self):
        t, yaw = self.c.get_target()
        for r, v in zip(self.rows, t):
            r.set_value(float(v))
        self.yaw_row.set_value(math.degrees(yaw))
        tq = self.c.get_target_q()
        for r, n in zip(self.joint_rows, ARM_JOINTS):
            r.set_value(math.degrees(tq[n]))

    def _mode(self):
        return "joint" if self.tabs.currentIndex() == 1 else "cartesian"

    def _tab_changed(self, _):
        self.live_box.setChecked(False)                 # switching mode always stops live follow
        if self.c.sync():
            self._show_target()
        self._log(f"mode: {'joints' if self._mode() == 'joint' else 'cartesian'}  (target synced to the robot)")

    # ------------------------------------------------------------------ actions
    def _axis(self, i, v):
        t, _ = self.c.get_target()
        t[i] = v
        self.c.set_target(xyz=t)

    def _speed(self, v):
        self.c.speed = v / 100.0
        self.speed_label.setText(f"{v} %  ({V_MAX * v:.0f} cm/s · {math.degrees(JOINT_VMAX) * v / 100.0:.0f} °/s)")

    def _sync_silent(self):
        if self.c.sync():
            self._show_target()

    def _sync(self):
        if self.c.sync():
            self._show_target()
            self._log("target synced to the robot")
        else:
            self._log(self.c.status[1])

    def _live_toggled(self, on):
        ok, msg = self.c.set_live(on, self._mode())
        if on and not ok:
            self.live_box.blockSignals(True)
            self.live_box.setChecked(False)
            self.live_box.blockSignals(False)
            self._log("live follow refused: " + msg)
            self.c.status = ("err", msg)
        elif on:
            self._show_target()
            self._log(f"live follow ON ({self._mode()} mode, target synced to the robot)")
            self._mark(f"live ON ({self._mode()})")
        else:
            self._log("live follow OFF")
            self._mark("live OFF")

    def _stop(self):
        self.c.stop()
        self.live_box.blockSignals(True)
        self.live_box.setChecked(False)
        self.live_box.blockSignals(False)
        self._log("STOP")
        self._mark("STOP")

    def _home(self):
        self._mark("home")
        self._planned(self.b.go_home())

    def _planned(self, started):
        if started:
            self.live_box.setChecked(False)
            self.busy = True
        else:
            self._log("busy: wait for the current motion or press STOP")

    def _go(self):
        self.live_box.setChecked(False)
        self._mark(f"planned move ({self._mode()})")
        if self._mode() == "joint":
            self._planned(self.b.plan_joints(self.c.get_target_q(), self.speed.value() / 100.0))
        else:
            t, yaw = self.c.get_target()
            self._planned(self.b.plan_move(t, yaw, self.speed.value() / 100.0))

    def _ready(self):
        x, y, z, yaw = READY
        self.c.set_target(xyz=(x, y, z), yaw=yaw)
        self._show_target()
        self.live_box.setChecked(False)
        self._mark("ready pose")
        self._planned(self.b.plan_move(self.c.get_target()[0], yaw, self.speed.value() / 100.0))

    @QtCore.pyqtSlot(bool, str)
    def _planned_done(self, ok, text):
        self.busy = False
        self._mark("planned move done" if ok else "planned move FAILED")
        self.c.status = ("ok", "planned move finished") if ok else ("err", "planned move failed")
        self._log(("done: " if ok else "FAILED: ") + text)
        if self.c.sync():
            self._show_target()

    def _grip_changed(self, v):
        self._grip_pending = v
        if not self._grip_timer.isActive():
            self._grip_timer.start()

    def _grip_set(self, v):
        self._mark(f"gripper -> {v:.2f}")
        self.grip.set_value(v)
        self._grip_changed(v)

    def _grip_send(self):
        if self._grip_pending is None:
            self._grip_timer.stop()
            return
        self.b.publish_gripper(self._grip_pending, 0.3)
        self._grip_pending = None

    def _to_object(self):
        it = self.tracker.get(self.obj_combo.currentData())
        if it is None:
            self._log("no object selected / seen")
            return
        label = self.obj_combo.currentText()
        if self._mode() == "joint":                        # objects are Cartesian targets
            self.tabs.setCurrentIndex(0)                   # (this stops live follow and syncs the targets first)
        c = it["pos"] + [0, 0, self.obj_lift.value()]
        self.c.set_target(xyz=c)
        self._show_target()
        self._mark(f"target = {label}")
        self._log(f"target = {label} + {self.obj_lift.value():.2f} m"
                  + ("" if np.allclose(self.c.get_target()[0], c) else "  (clipped to the workspace box)")
                  + ("" if self.c.live else "  - turn on Live follow or press Go (planned)"))

    # ------------------------------------------------------------------ periodic refresh
    def _refresh(self):
        st = self.b.state()

        def led(txt, ok):
            return f'<span style="color:{"#43a047" if ok else "#e53935"}">●</span> {txt}  '
        self.leds.setText(led("joint_states", st["age"] is not None and st["age"] < 1.0) + led("move_group", st["move_group"])
                          + led("IK", st["ik_ready"]) + led("collision check", st.get("valid_ready", True)) + led(f'tip pose ({st.get("tip_src", "TF")})', st["tcp"] is not None)
                          + led(f'objects ({len(st["dets"])})', bool(st["dets"])))
        T = st["tcp"]
        if T is not None:
            p = T[:3, 3]
            t, _ = self.c.get_target()
            err = float(np.linalg.norm(t - p)) * 1000
            self.now_label.setText(f"tip now: x {p[0]:+.3f}  y {p[1]:+.3f}  z {p[2]:+.3f}  yaw "
                                   f"{math.degrees(yaw_of_top_down(T[:3, :3])):+4.0f}°")
            self.err_label.setText(f"error {err:.0f} mm")
        for nl, n in zip(self.joint_now, ARM_JOINTS):
            if n in st["q"]:
                nl.setText(f"now {math.degrees(st['q'][n]):+6.1f}°")
        if not self._limits_applied:                        # URDF limits arrive on /robot_description
            lim = self.b.joint_limits()
            if lim:
                self.c.joint_limits.update(lim)
                for r, n in zip(self.joint_rows, ARM_JOINTS):
                    if n in lim:
                        r.set_range(math.degrees(lim[n][0]), math.degrees(lim[n][1]))
                self._limits_applied = True
        seq = st.get("det_seq")
        if seq is None or seq != self._det_seq:                       # only when a new detection message arrived
            self._det_seq = seq
            self.tracker.update(st["dets"], time.time())
        else:
            self.tracker.update([], time.time())                      # just let old objects expire
        listing = self.tracker.listing()
        if listing != self._obj_key and not self.obj_combo.view().isVisible():
            cur = self.obj_combo.currentData()
            self.obj_combo.blockSignals(True)
            self.obj_combo.clear()
            for uid, label in listing:
                self.obj_combo.addItem(label, uid)
            idx = self.obj_combo.findData(cur) if cur is not None else -1
            self.obj_combo.setCurrentIndex(idx if idx >= 0 else 0)
            self.obj_combo.blockSignals(False)
            self._obj_key = listing
        it = self.tracker.get(self.obj_combo.currentData())
        if it is None:
            self.obj_pos.setText("no object seen")
        else:
            p = it["pos"]
            old = time.time() - it["last"]
            self.obj_pos.setText(f"x {p[0]:+.3f}  y {p[1]:+.3f}  z {p[2]:+.3f}" + (f"   (not seen for {old:.0f} s)" if old > 1.0 else ""))
        if self.rec is not None:
            with self.rec._lock:
                n_js, n_cmd = len(self.rec.js), len(self.rec.cmd)
            el = int(time.time() - self.rec_t0)
            warn = "" if n_js > 0 or el < 2 else "   ⚠ no /joint_states received!"
            self.rec_info.setText(f"● REC {el // 60:02d}:{el % 60:02d}   {n_js} joint samples, {n_cmd} live commands{warn}")
        lvl, txt = self.c.status
        if self.busy:
            lvl, txt = "info", "planned motion running…"
        self.status_label.setText(f'<span style="color:{self.LEVEL[lvl]}">{txt}</span>')
        if self.live_box.isChecked() and not self.c.live:          # controller switched itself off (safety)
            self.live_box.blockSignals(True)
            self.live_box.setChecked(False)
            self.live_box.blockSignals(False)
            self._log(self.c.status[1])
        q = st["q"].get(GRIPPER_JOINT)
        self.grip.label.setToolTip("" if q is None else f"current {q:.3f} rad")

    # ------------------------------------------------------------------ recording
    def _mark(self, text, log=False):
        if self.rec is not None:
            self.rec.mark(text)
            if log:
                self._log(f"marker: {text}")

    def _cmd_sample(self):
        """What the controller is commanding right now (sampled by the recorder at 20 Hz, only while live)."""
        c = self.c
        if not c.live:
            return None
        if c.mode == "joint":
            q = c.cmd_q
            return dict(live=True, mode="joint", cmd_q=None if q is None else [q[n] for n in ARM_JOINTS])
        q, t = c.q_cmd, c.get_target()[0]
        return dict(live=True, mode="cartesian", target_xyz=t, setpoint_xyz=c.cmd,
                    cmd_q=None if q is None else [q[n] for n in ARM_JOINTS])

    def _rec_toggle(self):
        if self.rec is None:
            self._rec_start()
        else:
            self._rec_stop()

    def _rec_start(self):
        if not HAVE_LOGGER:
            self._log("recording unavailable: experiment_logger.py could not be imported")
            return
        try:
            import matplotlib                                       # noqa: F401
        except ImportError:
            self._log("recording needs matplotlib:  sudo apt install python3-matplotlib")
            return
        self.rec = ExperimentRecorder(tcp_provider=lambda: self.b.state()["tcp"], command_provider=self._cmd_sample)
        self.rec_t0 = time.time()
        self.rec.mark("recording start")
        self.rec_btn.setText("■  Stop && save")
        self.rec_btn.setStyleSheet("font-weight:bold; padding:6px; background:#c62828; color:white;")
        self.rec_name.setEnabled(False)
        self._log("recording started")

    def _rec_stop(self, blocking=False):
        rec, self.rec = self.rec, None
        if rec is None:
            return
        label = "".join(ch for ch in self.rec_name.text().strip().replace(" ", "_") if ch.isalnum() or ch in "-_")
        rec.mark("recording stop")
        self.rec_btn.setEnabled(False)
        self.rec_btn.setText("saving…")
        self.rec_btn.setStyleSheet("padding:6px;")

        def work():
            out, text = "", ""
            try:
                out = rec.save(self.exp_dir, label)
                with open(os.path.join(out, "summary.txt")) as f:
                    text = f.read()
            except Exception as e:                                  # noqa: BLE001
                text = f"could not save the recording: {e}"
            finally:
                try:
                    rec.shutdown()
                except Exception:                                   # noqa: BLE001
                    pass
            self.saved.emit(out, text)
        if blocking:
            work()
        else:
            threading.Thread(target=work, daemon=True).start()

    def _save_done(self, out, text):
        self.rec_btn.setEnabled(True)
        self.rec_btn.setText("●  Record")
        self.rec_btn.setStyleSheet("font-weight:bold; padding:6px;")
        self.rec_name.setEnabled(True)
        if out:
            self.last_run = out
            self._log(f"saved: {out}")
            keep = [l for l in text.splitlines() if l.startswith(("duration", "TCP:", "live ", "NOTE"))]
            for l in keep:
                self._log("   " + l)
        else:
            self._log(text)
        self.rec_info.setText("saved: " + (out or "FAILED"))

    def _open_folder(self):
        path = self.last_run or os.path.expanduser(self.exp_dir)
        os.makedirs(path, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def closeEvent(self, ev):
        self._timer.stop()
        try:
            if self.rec is not None:                     # do not lose a running recording
                self._rec_stop(blocking=True)
            self.b.shutdown()
        finally:
            super().closeEvent(ev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ws", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="allowed region of the tip, metres, robot frame")
    ap.add_argument("--speed", type=float, default=0.3, help="initial speed scaling of planned moves")
    ap.add_argument("--exp-dir", default=EXPERIMENTS_DIR, help="base folder for the recorded runs")
    args, qt_args = ap.parse_known_args(sys.argv[1:] if sys.argv[1:2] != ["--ros-args"] else [])
    if not HAVE_ROS:
        sys.exit("ROS 2 Python modules not found - source /opt/ros/jazzy/setup.bash and your workspace first")
    app = QtWidgets.QApplication([sys.argv[0]] + qt_args)
    backend = RosBackend(speed=args.speed)
    lo, hi = (args.ws[:3], args.ws[3:]) if args.ws else (WS_LO, WS_HI)
    ctrl = JogController(backend, lo, hi)
    backend.controller = ctrl
    win = MainWindow(ctrl, backend, args.exp_dir)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()