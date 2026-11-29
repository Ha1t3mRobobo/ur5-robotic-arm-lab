"""Interface between the commander UI and the robot, plus a ROS-free DemoBridge.

The UI only talks to a *bridge*:
    bridge.start() / shutdown()
    bridge.snapshot()                       -> dict (see BridgeBase.empty_snapshot)
    bridge.move_to(x, y, z, yaw, linear, speed)   bridge.go_home(speed)
    bridge.set_gripper(angle, speed)              bridge.stop()
    bridge.check_ik(request_id, x, y, z, yaw)     (answer arrives on the ik_result signal)
RosBridge (ui_ros_bridge.py) is the real one; DemoBridge below fakes everything so the UI can be
tried and tested without ROS / Gazebo:   ros2 run ur5_gazebo_moveit commander_ui.py --demo
"""
import os
import time

import numpy as np
from PyQt5 import QtCore

import ui_geometry as geo

HOME = {"shoulder_pan_joint": 0.0, "shoulder_lift_joint": -1.57, "elbow_joint": 0.0,
        "wrist_1_joint": -1.57, "wrist_2_joint": 0.0, "wrist_3_joint": 0.0,
        "robotiq_85_left_knuckle_joint": 0.0}


class BridgeBase(QtCore.QObject):
    log = QtCore.pyqtSignal(str)
    busy_changed = QtCore.pyqtSignal(bool)
    command_done = QtCore.pyqtSignal(bool, str)
    ik_result = QtCore.pyqtSignal(int, bool)

    @staticmethod
    def empty_snapshot():
        return dict(urdf=None, resolver=None, joints={}, joint_seq=0, joint_age=None,
                    detections=[], det_seq=0, det_age=None, color=None, color_seq=0, depth=None, K=None, T_wc=None,
                    cloud=None, cloud_seq=0, move_group=False, busy=False)

    def start(self): ...
    def shutdown(self): ...
    def snapshot(self): return self.empty_snapshot()
    def move_to(self, x, y, z, yaw, linear, speed): ...
    def go_home(self, speed): ...
    def set_gripper(self, angle, speed): ...
    def stop(self): ...
    def check_ik(self, rid, x, y, z, yaw): ...


# camera of the world file / launch file: camera_link pose + optical rotation (keep in sync with the launch file)
CAM_LINK_XYZ = (0.85, 0.0, 0.65)
CAM_LINK_Q = (-0.4349655, 0.0, 0.9004471, 0.0)
CAM_OPT_Q = (-0.5, 0.5, -0.5, 0.5)


class DemoBridge(BridgeBase):
    """Fake robot: static home pose, synthetic RGB-D camera of the pick-and-place world."""
    OBJECTS = [  # name, x, y, z_top, size_x, size_y, yaw
        ("red_box", 0.45, 0.20, 0.05, 0.05, 0.05, 0.3), ("green_box", 0.55, 0.05, 0.05, 0.05, 0.05, 0.0),
        ("yellow_box", 0.40, -0.15, 0.08, 0.04, 0.04, -0.4), ("blue_cylinder", 0.50, 0.30, 0.09, 0.06, 0.06, 0.0),
        ("orange_cylinder", 0.30, 0.25, 0.06, 0.05, 0.05, 0.0)]
    COL = {"red": (0.9, 0.1, 0.1), "green": (0.1, 0.7, 0.1), "blue": (0.1, 0.2, 0.9),
           "yellow": (0.95, 0.8, 0.1), "orange": (1.0, 0.5, 0.0)}

    def __init__(self, urdf_path, src_dir):
        super().__init__()
        self.urdf = open(urdf_path, encoding="utf-8", errors="replace").read()
        self.src_dir = src_dir
        self.joints = dict(HOME)
        self.jseq = 1
        self._busy = False
        self.K = [500.0, 0, 320.0, 0, 500.0, 240.0, 0, 0, 1.0]
        Tl = geo.make_T(CAM_LINK_XYZ)
        Tl[:3, :3] = geo.quat_to_R(*CAM_LINK_Q)
        To = np.eye(4)
        To[:3, :3] = geo.quat_to_R(*CAM_OPT_Q)
        self.T_wc = Tl @ To
        self.dets = [dict(name=n, center=(x, y, zt / 2), size=(sx, sy, zt), yaw=yaw)
                     for n, x, y, zt, sx, sy, yaw in self.OBJECTS]
        self._render()

    def _render(self):
        h, w = 480, 640
        vs, us = np.mgrid[0:h, 0:w]
        d_opt = np.stack([(us - self.K[2]) / self.K[0], (vs - self.K[5]) / self.K[4], np.ones_like(us, float)], -1)
        d_w = d_opt @ self.T_wc[:3, :3].T
        o = self.T_wc[:3, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (0.0 - o[2]) / d_w[..., 2]
        depth = np.where(t > 0, t, np.inf)
        rgb = np.zeros((h, w, 3), np.float32)
        rgb[:] = (0.62, 0.50, 0.38)
        hit = o + t[..., None] * d_w
        off = (np.abs(hit[..., 0] - 0.35) > 0.6) | (np.abs(hit[..., 1]) > 0.45)
        rgb[off] = (0.45, 0.45, 0.47)
        for name, x, y, zt, sx, sy, yaw in self.OBJECTS:
            with np.errstate(divide="ignore", invalid="ignore"):
                t2 = (zt - o[2]) / d_w[..., 2]
            p = o + t2[..., None] * d_w
            c, s = np.cos(-yaw), np.sin(-yaw)
            lx, ly = (p[..., 0] - x) * c - (p[..., 1] - y) * s, (p[..., 0] - x) * s + (p[..., 1] - y) * c
            m = (t2 > 0) & (t2 < depth) & (np.abs(lx) < sx / 2) & (np.abs(ly) < sy / 2)
            depth[m] = t2[m]
            rgb[m] = self.COL[name.split("_")[0]]
        rgb += np.random.default_rng(0).normal(0, 0.01, rgb.shape)
        self.color = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        self.depth = depth.astype(np.float32)
        pts, uv = geo.depth_to_points(self.depth, self.K, stride=4)
        pw = geo.transform_points(self.T_wc, pts)
        keep = (pw[:, 2] > -0.03) & (pw[:, 2] < 0.7) & (np.abs(pw[:, 1]) < 0.6) & (pw[:, 0] > -0.1) & (pw[:, 0] < 1.0)
        self.cloud = (pw[keep], self.color[uv[keep, 1], uv[keep, 0]] / 255.0)

    # -- interface
    def snapshot(self):
        s = self.empty_snapshot()
        s.update(urdf=self.urdf, resolver=lambda pkg: os.path.join(self.src_dir, pkg), joints=self.joints,
                 joint_seq=self.jseq, joint_age=0.0, detections=self.dets, det_seq=1, det_age=0.0,
                 color=self.color, color_seq=1, depth=self.depth, K=self.K, T_wc=self.T_wc,
                 cloud=self.cloud, cloud_seq=1, move_group=True, busy=self._busy)
        return s

    def _fake(self, text, after=None, secs=1.0):
        self._busy = True
        self.busy_changed.emit(True)
        self.log.emit(f"[demo] {text}")

        def done():
            if after:
                after()
            self._busy = False
            self.busy_changed.emit(False)
            self.command_done.emit(True, text)
        QtCore.QTimer.singleShot(int(secs * 1000), done)

    def move_to(self, x, y, z, yaw, linear, speed):
        self._fake(f"move to ({x:.3f}, {y:.3f}, {z:.3f}) yaw={np.degrees(yaw):.0f}° "
                   f"{'linear' if linear else 'free'} speed={speed:.2f}  (robot not simulated in demo mode)")

    def go_home(self, speed):
        self._fake("home")

    def set_gripper(self, angle, speed):
        def apply():
            self.joints["robotiq_85_left_knuckle_joint"] = float(angle)
            self.jseq += 1
        self._fake(f"gripper -> {angle:.3f} rad", apply, 0.5)

    def stop(self):
        self.log.emit("[demo] stop")

    def check_ik(self, rid, x, y, z, yaw):
        reachable = np.hypot(x, y) < 0.72 and z > 0.0
        QtCore.QTimer.singleShot(150, lambda: self.ik_result.emit(rid, bool(reachable)))
