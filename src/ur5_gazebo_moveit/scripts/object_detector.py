#!/usr/bin/env python3
"""ROS 2 node: detect the objects on the table from the RGB-D camera and localize them in `world`.

Subscribes : /camera/color/image_raw, /camera/depth/image_raw, /camera/color/camera_info  (+ TF)
Publishes  : /detected_objects          vision_msgs/Detection3DArray   (frame `world`, = robot base, z=0 on the table)
             /detected_objects/markers  visualization_msgs/MarkerArray (RViz)
             /camera/debug_image        sensor_msgs/Image              (annotated RGB)

  ros2 run ur5_gazebo_moveit object_detector.py
  ros2 topic echo /detected_objects --once

Parameters: see config/perception.yaml.  The algorithm itself lives in object_detection.py.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import Pose
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

import object_detection as od

COLORS = {"red": (0.9, 0.1, 0.1), "green": (0.1, 0.7, 0.1), "blue": (0.1, 0.2, 0.9),
          "yellow": (0.95, 0.8, 0.1), "orange": (1.0, 0.5, 0.0)}


def image_to_numpy(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> numpy (no cv_bridge needed). Colour images are returned as RGB."""
    h, w, enc = msg.height, msg.width, msg.encoding
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if enc in ("rgb8", "bgr8"):
        img = buf.reshape(h, msg.step)[:, : w * 3].reshape(h, w, 3)
        return img[..., ::-1] if enc == "bgr8" else img
    if enc == "32FC1":
        return np.frombuffer(msg.data, dtype=np.float32).reshape(h, msg.step // 4)[:, :w]
    if enc == "16UC1":    # millimetres
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(h, msg.step // 2)[:, :w] / 1000.0
    raise ValueError(f"unsupported image encoding {enc}")


class ObjectDetector(Node):
    def __init__(self):
        super().__init__("object_detector")
        P = self.declare_parameter
        self.color_topic = P("color_topic", "/camera/color/image_raw").value
        self.depth_topic = P("depth_topic", "/camera/depth/image_raw").value
        self.info_topic = P("info_topic", "/camera/color/camera_info").value
        self.camera_frame = P("camera_frame", "camera_optical_frame").value
        self.target_frame = P("target_frame", "world").value
        self.rate_hz = P("rate_hz", 2.0).value
        self.table_z = P("table_z", 0.0).value
        self.min_height = P("min_height", 0.015).value
        self.roi_x = P("roi_x", [0.12, 0.85]).value
        self.roi_y = P("roi_y", [-0.43, 0.43]).value
        self.min_size = P("min_size", 0.015).value
        self.max_size = P("max_size", 0.12).value
        self.top_band = P("top_band", 0.008).value
        self.edge_jump = P("edge_jump", 0.012).value
        self.min_points = P("min_points", 60).value

        self.K = None
        self.last_t = -1e9
        self.last_names = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(CameraInfo, self.info_topic, self._on_info, qos_profile_sensor_data)
        sub_c = message_filters.Subscriber(self, Image, self.color_topic, qos_profile=qos_profile_sensor_data)
        sub_d = message_filters.Subscriber(self, Image, self.depth_topic, qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([sub_c, sub_d], queue_size=5, slop=0.05)
        self.sync.registerCallback(self._on_images)

        self.pub_det = self.create_publisher(Detection3DArray, "/detected_objects", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "/detected_objects/markers", 10)
        self.pub_dbg = self.create_publisher(Image, "/camera/debug_image", 1)
        self.get_logger().info(f"waiting for {self.color_topic} / {self.depth_topic} / {self.info_topic} ...")

    def _on_info(self, msg: CameraInfo):
        if self.K is None:
            self.K = list(msg.k)
            self.get_logger().info(f"camera intrinsics received: fx={msg.k[0]:.1f} cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}")

    def _on_images(self, color_msg: Image, depth_msg: Image):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.K is None or now - self.last_t < 1.0 / self.rate_hz:
            return
        try:
            tf = self.tf_buffer.lookup_transform(self.target_frame, self.camera_frame, Time(),
                                                 timeout=Duration(seconds=0.2))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"no TF {self.target_frame} <- {self.camera_frame}: {e}", throttle_duration_sec=5.0)
            return
        self.last_t = now
        t, q = tf.transform.translation, tf.transform.rotation
        T = od.pose_to_T(t.x, t.y, t.z, q.x, q.y, q.z, q.w)

        rgb = np.ascontiguousarray(image_to_numpy(color_msg))
        depth = image_to_numpy(depth_msg)
        dets = od.detect_objects(
            rgb, depth, self.K, T, table_z=self.table_z, min_height=self.min_height,
            roi_x=self.roi_x, roi_y=self.roi_y, min_size=self.min_size, max_size=self.max_size,
            top_band=self.top_band, min_points=self.min_points, edge_jump=self.edge_jump)

        self._publish(dets, color_msg.header.stamp)
        self._publish_debug(rgb, dets, color_msg)
        names = [d.name for d in dets]
        if names != self.last_names:
            self.last_names = names
            self.get_logger().info(f"{len(dets)} object(s):\n" + "\n".join(
                f"  {d.name:16s} x={d.x:+.3f} y={d.y:+.3f} z_center={d.center_z:.3f} "
                f"size={d.size_xy[0]*100:.1f}x{d.size_xy[1]*100:.1f}x{d.z_top*100:.1f} cm yaw={math.degrees(d.yaw):+.0f} deg"
                for d in dets))

    # ------------------------------------------------------------------ outputs
    @staticmethod
    def _pose(x, y, z, yaw) -> Pose:
        p = Pose()
        p.position.x, p.position.y, p.position.z = x, y, z
        p.orientation.z, p.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def _publish(self, dets, stamp):
        arr = Detection3DArray()
        arr.header.stamp, arr.header.frame_id = stamp, self.target_frame
        mk = MarkerArray()
        for i, d in enumerate(dets):
            pose = self._pose(d.x, d.y, d.center_z, d.yaw)       # centre of the object (box centre)
            det = Detection3D()
            det.header = arr.header
            det.id = d.name
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id, hyp.hypothesis.score = d.name, 1.0
            hyp.pose.pose = pose
            det.results.append(hyp)
            det.bbox.center = pose
            det.bbox.size.x, det.bbox.size.y, det.bbox.size.z = d.size_xy[0], d.size_xy[1], d.z_top
            arr.detections.append(det)

            m = Marker()
            m.header = arr.header
            m.ns, m.id = "objects", i
            m.type = Marker.CUBE if d.shape == "box" else Marker.CYLINDER
            m.action = Marker.ADD
            m.pose = pose
            m.scale.x, m.scale.y, m.scale.z = d.size_xy[0], d.size_xy[1], d.z_top
            m.color.r, m.color.g, m.color.b = COLORS.get(d.color, (0.7, 0.7, 0.7))
            m.color.a = 0.6
            m.lifetime = Duration(seconds=1.5).to_msg()
            mk.markers.append(m)
            t = Marker()
            t.header = arr.header
            t.ns, t.id = "labels", i
            t.type, t.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            t.pose = self._pose(d.x, d.y, d.z_top + 0.05, 0.0)
            t.scale.z = 0.03
            t.color.r = t.color.g = t.color.b = t.color.a = 1.0
            t.text = f"{d.name}\n({d.x:.2f}, {d.y:.2f})"
            t.lifetime = m.lifetime
            mk.markers.append(t)
        self.pub_det.publish(arr)
        self.pub_mk.publish(mk)

    def _publish_debug(self, rgb, dets, src: Image):
        if self.pub_dbg.get_subscription_count() == 0:
            return
        img = od.draw_debug(rgb, dets)
        out = Image()
        out.header, out.height, out.width = src.header, img.shape[0], img.shape[1]
        out.encoding, out.step, out.data = "rgb8", img.shape[1] * 3, img.tobytes()
        self.pub_dbg.publish(out)


def main():
    rclpy.init()
    node = ObjectDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
