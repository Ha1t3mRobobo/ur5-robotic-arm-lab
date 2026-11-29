#!/usr/bin/env python3
"""Point-and-click commander for the UR5 + Robotiq 85: a 3D view of the robot, a translucent workspace
box, the depth-camera cloud / detected objects, and a goal that you set by *touching a point*.

  ros2 run ur5_gazebo_moveit commander_ui.py            # with the simulation running
  ros2 run ur5_gazebo_moveit commander_ui.py --demo     # no ROS needed (fake robot + synthetic camera)

Setting a goal (left click, a drag rotates the view, wheel zooms, middle/right drag pans):
  * in the 3D view   -> "Surface" mode: the detected object under the cursor, else the depth-camera point,
                        else the table.   "Plane" mode: the point where the ray crosses a horizontal plane
                        of chosen height (shown inside the box).
  * in the camera image -> the pixel is back-projected with the depth image (exact 3D point).
The robot goes to  picked point + "height above point"  with the gripper pointing down.  Goals outside the
workspace box are refused.  Esc = STOP.
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

import ui_geometry as geo
from ui_robot_model import RobotModel
from ui_viewer3d import ImagePanel, Viewer3D

# ---- defaults you may want to change ------------------------------------------------------------
WS_LO = (0.20, -0.40, 0.02)      # workspace box (robot frame, metres): x, y, z minimum
WS_HI = (0.70, 0.40, 0.40)       #                                      x, y, z maximum
WS_RGBA = (0.2, 0.75, 0.9, 0.5)  # colour + alpha of the box
DEFAULT_LIFT = 0.10              # goal = picked point + this height
GRIPPER_MAX = 0.804
TCP_LINK = "robotiq_85_tcp"
# ---------------------------------------------------------------------------------------------------


def dspin(lo, hi, val, step=0.01, dec=3, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, bridge, ws_lo=WS_LO, ws_hi=WS_HI):
        super().__init__()
        self.bridge = bridge
        self.setWindowTitle("UR5 commander")
        self.resize(1500, 900)
        self.model = None
        self.link_T = {}
        self.pick = None             # picked 3D point (robot frame)
        self.goal = None             # TCP goal = pick + lift
        self.ik_ok = None            # None unknown/checking, True/False
        self.ik_rid = 0
        self.busy = False
        self._seq = dict(j=-1, d=-1, c=-1, cloud=-1)
        self._cam_key = None
        self._snap = bridge.empty_snapshot()

        # ------------------------------------------------------------ widgets
        self.view = Viewer3D()
        self.view.set_workspace(ws_lo, ws_hi, WS_RGBA)
        self.image = ImagePanel()
        self.image.setFixedHeight(260)

        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(6, 6, 6, 6)
        rl.addWidget(self._box("Camera (click a pixel to set the goal)", self.image))
        rl.addWidget(self._goal_box())
        rl.addWidget(self._gripper_box())
        rl.addWidget(self._motion_box())
        rl.addWidget(self._view_box(ws_lo, ws_hi))
        self.log_view = QtWidgets.QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        self.log_view.setFixedHeight(130)
        rl.addWidget(self._box("Log", self.log_view))
        rl.addStretch(1)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(right)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(420)

        split = QtWidgets.QSplitter()
        split.addWidget(self.view)
        split.addWidget(scroll)
        split.setStretchFactor(0, 1)
        self.setCentralWidget(split)

        self.led = {k: QtWidgets.QLabel() for k in ("joint_states", "move_group", "camera", "objects")}
        for l in self.led.values():
            self.statusBar().addPermanentWidget(l)
        self.tcp_label = QtWidgets.QLabel("TCP: –")
        self.statusBar().addWidget(self.tcp_label)

        QtWidgets.QShortcut(QtGui.QKeySequence("Esc"), self, activated=self._stop)

        # ------------------------------------------------------------ signals
        self.view.clicked.connect(self._on_view_click)
        self.image.clicked.connect(self._on_image_click)
        bridge.log.connect(self._log)
        bridge.busy_changed.connect(self._on_busy)
        bridge.command_done.connect(lambda ok, t: self._log(("done: " if ok else "FAILED: ") + t))
        bridge.ik_result.connect(self._on_ik)
        self._ik_timer = QtCore.QTimer(singleShot=True, interval=150, timeout=self._request_ik)
        self._timer = QtCore.QTimer(interval=33, timeout=self._tick)
        self._timer.start()
        self._refresh_buttons()
        self._on_plane_changed()
        self._log("click in the 3D view or in the camera image to choose a goal")

    # ================================================================== layout helpers
    @staticmethod
    def _box(title, widget_or_layout):
        g = QtWidgets.QGroupBox(title)
        if isinstance(widget_or_layout, QtWidgets.QLayout):
            g.setLayout(widget_or_layout)
        else:
            l = QtWidgets.QVBoxLayout(g)
            l.setContentsMargins(4, 4, 4, 4)
            l.addWidget(widget_or_layout)
        return g

    def _goal_box(self):
        g = QtWidgets.QGroupBox("Goal")
        f = QtWidgets.QFormLayout(g)
        self.pick_mode = QtWidgets.QComboBox()
        self.pick_mode.addItems(["Surface (objects / depth cloud / table)", "Plane at height Z"])
        self.pick_mode.currentIndexChanged.connect(self._on_plane_changed)
        self.plane_z = dspin(0.0, 0.6, 0.10, 0.01, 3, " m")
        self.plane_z.valueChanged.connect(self._on_plane_changed)
        self.lift = dspin(0.0, 0.5, DEFAULT_LIFT, 0.01, 3, " m")
        self.lift.valueChanged.connect(self._on_lift_changed)
        self.gx, self.gy, self.gz = (dspin(-1, 1, 0, 0.01, 3, " m") for _ in range(3))
        self.gyaw = dspin(-180, 180, 0, 5, 1, " °")
        for s in (self.gx, self.gy, self.gz, self.gyaw):
            s.valueChanged.connect(self._on_spin_changed)
        self.pick_label = QtWidgets.QLabel("nothing picked yet")
        self.state_label = QtWidgets.QLabel("")
        self.state_label.setWordWrap(True)
        f.addRow("Pick mode", self.pick_mode)
        f.addRow("Goal height (plane mode)", self.plane_z)
        f.addRow("Height above point", self.lift)
        f.addRow("Goal X", self.gx)
        f.addRow("Goal Y", self.gy)
        f.addRow("Goal Z", self.gz)
        f.addRow("Gripper yaw", self.gyaw)
        f.addRow("Picked", self.pick_label)
        f.addRow(self.state_label)
        return g

    def _gripper_box(self):
        g = QtWidgets.QGroupBox("Gripper  (0 = open, 0.804 = closed)")
        l = QtWidgets.QGridLayout(g)
        self.grip_spin = dspin(0.0, GRIPPER_MAX, 0.45, 0.01, 3, " rad")
        self.grip_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.grip_slider.setRange(0, int(GRIPPER_MAX * 1000))
        self.grip_slider.setValue(450)
        self.grip_slider.valueChanged.connect(lambda v: self.grip_spin.setValue(v / 1000.0))
        self.grip_spin.valueChanged.connect(lambda v: self.grip_slider.setValue(int(v * 1000)))
        self.grip_now = QtWidgets.QLabel("current: –")
        self.b_open, self.b_close, self.b_grip = (QtWidgets.QPushButton(t) for t in ("Open", "Close", "Go to angle"))
        self.b_open.clicked.connect(lambda: self._gripper(0.0))
        self.b_close.clicked.connect(lambda: self._gripper(GRIPPER_MAX))
        self.b_grip.clicked.connect(lambda: self._gripper(self.grip_spin.value()))
        l.addWidget(self.grip_slider, 0, 0, 1, 2)
        l.addWidget(self.grip_spin, 0, 2)
        l.addWidget(self.b_open, 1, 0)
        l.addWidget(self.b_close, 1, 1)
        l.addWidget(self.b_grip, 1, 2)
        l.addWidget(self.grip_now, 2, 0, 1, 3)
        return g

    def _motion_box(self):
        g = QtWidgets.QGroupBox("Motion")
        l = QtWidgets.QGridLayout(g)
        self.linear = QtWidgets.QCheckBox("straight line (Cartesian)")
        self.speed = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speed.setRange(5, 100)
        self.speed.setValue(30)
        self.speed_label = QtWidgets.QLabel("speed 30 %")
        self.speed.valueChanged.connect(lambda v: self.speed_label.setText(f"speed {v} %"))
        self.b_move = QtWidgets.QPushButton("Move to goal")
        self.b_move.setStyleSheet("font-weight:bold; padding:8px;")
        self.b_home = QtWidgets.QPushButton("Home")
        self.b_stop = QtWidgets.QPushButton("STOP  (Esc)")
        self.b_stop.setStyleSheet("background:#c62828; color:white; font-weight:bold; padding:8px;")
        self.b_move.clicked.connect(self._move)
        self.b_home.clicked.connect(lambda: self.bridge.go_home(self.speed.value() / 100.0))
        self.b_stop.clicked.connect(self._stop)
        l.addWidget(self.linear, 0, 0, 1, 2)
        l.addWidget(self.speed, 1, 0)
        l.addWidget(self.speed_label, 1, 1)
        l.addWidget(self.b_move, 2, 0, 1, 2)
        l.addWidget(self.b_home, 3, 0)
        l.addWidget(self.b_stop, 3, 1)
        return g

    def _view_box(self, lo, hi):
        g = QtWidgets.QGroupBox("View / workspace")
        l = QtWidgets.QGridLayout(g)
        self.checks = {}
        for i, (key, text) in enumerate([("robot", "robot"), ("ws", "workspace box"), ("table", "table"),
                                         ("cloud", "depth cloud"), ("objects", "objects"), ("frustum", "camera frustum")]):
            c = QtWidgets.QCheckBox(text)
            c.setChecked(True)
            c.toggled.connect(self._apply_visibility)
            self.checks[key] = c
            l.addWidget(c, i // 3, i % 3)
        self.ws_spins = []
        for r, (axis, i) in enumerate((("x", 0), ("y", 1), ("z", 2))):
            l.addWidget(QtWidgets.QLabel(f"{axis} min / max"), 2 + r, 0)
            a, b = dspin(-1.5, 1.5, lo[i], 0.01, 2, " m"), dspin(-1.5, 1.5, hi[i], 0.01, 2, " m")
            a.valueChanged.connect(self._ws_changed)
            b.valueChanged.connect(self._ws_changed)
            self.ws_spins.append((a, b))
            l.addWidget(a, 2 + r, 1)
            l.addWidget(b, 2 + r, 2)
        self.ws_color = QtWidgets.QPushButton("box colour…")
        self.ws_color.clicked.connect(self._pick_ws_color)
        self.ws_alpha = dspin(0.05, 1.0, WS_RGBA[3], 0.05, 2)
        self.ws_alpha.valueChanged.connect(self._ws_changed)
        l.addWidget(self.ws_color, 5, 0)
        l.addWidget(QtWidgets.QLabel("alpha"), 5, 1)
        l.addWidget(self.ws_alpha, 5, 2)
        return g

    # ================================================================== workspace / view options
    def _ws_limits(self):
        lo = tuple(a.value() for a, _ in self.ws_spins)
        hi = tuple(b.value() for _, b in self.ws_spins)
        return lo, hi

    def _ws_changed(self, *_):
        lo, hi = self._ws_limits()
        rgba = (*self.view.ws_rgba[:3], self.ws_alpha.value())
        self.view.set_workspace(lo, hi, rgba)
        self._on_plane_changed()
        self._update_goal()

    def _pick_ws_color(self):
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor.fromRgbF(*self.view.ws_rgba[:3]), self)
        if c.isValid():
            self.view.set_workspace(*self._ws_limits(), (c.redF(), c.greenF(), c.blueF(), self.ws_alpha.value()))

    def _apply_visibility(self, *_):
        ch = self.checks
        self.view.set_robot_visible(ch["robot"].isChecked())
        self.view.ws_mesh.setVisible(ch["ws"].isChecked())
        self.view.ws_edges.setVisible(ch["ws"].isChecked())
        self.view.table.setVisible(ch["table"].isChecked())
        self.view.cloud.setVisible(ch["cloud"].isChecked())
        self.view.tcp_sphere.setVisible(ch["robot"].isChecked())
        self._seq["d"] = -1            # redraw objects
        self._cam_key = None           # redraw frustum

    def _on_plane_changed(self, *_):
        plane_mode = self.pick_mode.currentIndex() == 1
        self.plane_z.setEnabled(plane_mode)
        self.lift.setEnabled(not plane_mode)
        self.view.set_plane(self.plane_z.value(), plane_mode)

    # ================================================================== picking
    def _cloud_points(self):
        c = self._snap.get("cloud")
        return c[0] if (c is not None and self.checks["cloud"].isChecked()) else None

    def _objects(self):
        return self._snap["detections"] if self.checks["objects"].isChecked() else []

    def _on_view_click(self, x, y):
        o, d = self.view.ray_at(x, y)
        mode = "plane" if self.pick_mode.currentIndex() == 1 else "surface"
        pick = geo.pick_point(o, d, self._objects(), self._cloud_points(), mode, self.plane_z.value())
        if pick is None:
            self._log("no point under the cursor")
            return
        self._set_pick(pick.point, pick.label)

    def _on_image_click(self, u, v):
        s = self._snap
        if s["depth"] is None or s["K"] is None or s["T_wc"] is None:
            self._log("camera not ready (depth / intrinsics / TF missing)")
            return
        pc = geo.pixel_to_point(s["depth"], s["K"], u, v)
        if pc is None:
            self._log("no valid depth at that pixel")
            return
        pw = geo.transform_points(s["T_wc"], pc[None])[0]
        o = s["T_wc"][:3, 3]
        d = (pw - o) / np.linalg.norm(pw - o)
        pick = geo.pick_point(o, d, self._objects(), None, "surface")
        if pick is not None and pick.kind == "object":          # snapped to a detected object
            self._set_pick(pick.point, pick.label)
        else:
            self._set_pick(pw, "depth pixel")

    def _set_pick(self, point, label):
        self.pick = np.asarray(point, float)
        p = self.pick
        self.pick_label.setText(f"{label}  ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})")
        self._apply_pick_to_goal()

    def _apply_pick_to_goal(self):
        if self.pick is None:
            return
        plane_mode = self.pick_mode.currentIndex() == 1
        g = self.pick + [0.0, 0.0, 0.0 if plane_mode else self.lift.value()]   # plane mode: the plane height IS the goal height
        for s, v in zip((self.gx, self.gy, self.gz), g):
            s.blockSignals(True)
            s.setValue(float(v))
            s.blockSignals(False)
        self._update_goal()

    def _on_lift_changed(self, *_):
        self._apply_pick_to_goal()

    def _on_spin_changed(self, *_):
        self._update_goal()

    # ================================================================== goal validity
    def _inside(self, g):
        lo, hi = self._ws_limits()
        return all(lo[i] - 1e-9 <= g[i] <= hi[i] + 1e-9 for i in range(3))

    def _update_goal(self):
        g = np.array([self.gx.value(), self.gy.value(), self.gz.value()])
        self.goal = g
        inside = self._inside(g)
        self.ik_ok = None
        if inside:
            self._ik_timer.start()
        self._refresh_goal_view()

    def _refresh_goal_view(self):
        if self.goal is None:
            return
        inside = self._inside(self.goal)
        ok = inside and self.ik_ok is not False
        self.view.set_goal(self.goal, ok)
        if not inside:
            txt, col = "outside the workspace box – move refused", "#e53935"
        elif self.ik_ok is None:
            txt, col = "inside workspace – checking reachability…", "#bbbbbb"
        elif self.ik_ok:
            txt, col = "inside workspace – reachable (IK ok)", "#43a047"
        else:
            txt, col = "inside workspace – IK failed (maybe unreachable / in collision; the check is strict)", "#fb8c00"
        self.state_label.setText(f'<span style="color:{col}">{txt}</span>')
        self._refresh_buttons()

    def _request_ik(self):
        if self.goal is None or not self._inside(self.goal):
            return
        self.ik_rid += 1
        g = self.goal
        self.bridge.check_ik(self.ik_rid, float(g[0]), float(g[1]), float(g[2]), math.radians(self.gyaw.value()))

    def _on_ik(self, rid, ok):
        if rid == self.ik_rid:
            self.ik_ok = ok
            self._refresh_goal_view()

    # ================================================================== commands
    def _refresh_buttons(self):
        can_goal = self.goal is not None and self._inside(self.goal)
        self.b_move.setEnabled(can_goal and not self.busy)
        for b in (self.b_home, self.b_open, self.b_close, self.b_grip):
            b.setEnabled(not self.busy)

    def _on_busy(self, busy):
        self.busy = busy
        self._refresh_buttons()

    def _move(self):
        if self.goal is None or not self._inside(self.goal):
            self._log("no valid goal")
            return
        g = self.goal
        self._log(f"-> moving to ({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f})")
        self.bridge.move_to(float(g[0]), float(g[1]), float(g[2]), math.radians(self.gyaw.value()),
                            self.linear.isChecked(), self.speed.value() / 100.0)

    def _gripper(self, angle):
        self.bridge.set_gripper(float(angle), self.speed.value() / 100.0)

    def _stop(self):
        self.bridge.stop()

    def _log(self, text):
        self.log_view.appendPlainText(time.strftime("%H:%M:%S  ") + text)

    # ================================================================== periodic refresh
    def _load_model(self, s):
        try:
            self.model = RobotModel(s["urdf"], s["resolver"])
        except Exception as e:                                   # noqa: BLE001
            self._log(f"could not load robot model: {e}")
            self.model = False
            return
        if self.model.missing:
            self._log(f"missing meshes: {sorted(set(self.model.missing))[:3]} ...")
        self.view.set_robot(self.model)
        self._seq["j"] = -1
        self._log(f"robot model loaded ({len(self.model.meshes)} links with meshes)")

    def _tick(self):
        s = self._snap = self.bridge.snapshot()
        if self.model is None and s["urdf"]:
            self._load_model(s)
        if self.model and s["joint_seq"] != self._seq["j"]:
            self._seq["j"] = s["joint_seq"]
            self.link_T = self.model.link_transforms(s["joints"])
            self.view.update_robot(self.link_T)
            if TCP_LINK in self.link_T:
                p = self.link_T[TCP_LINK][:3, 3]
                self.view.set_tcp(p)
                self.tcp_label.setText(f"TCP: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}) m")
            q = s["joints"].get("robotiq_85_left_knuckle_joint")
            if q is not None:
                self.grip_now.setText(f"current: {q:.3f} rad")
        if s["det_seq"] != self._seq["d"]:
            self._seq["d"] = s["det_seq"]
            self.view.set_objects(self._objects())
        if s["cloud_seq"] != self._seq["cloud"]:
            self._seq["cloud"] = s["cloud_seq"]
            c = s["cloud"]
            self.view.set_cloud(None if c is None else c[0], None if c is None else c[1])
        if s["color_seq"] != self._seq["c"]:
            self._seq["c"] = s["color_seq"]
            self.image.set_image(s["color"])
        key = (id(s["T_wc"]), None if s["K"] is None else s["K"][0], self.checks["frustum"].isChecked())
        if key != self._cam_key:
            self._cam_key = key
            size = (s["color"].shape[1], s["color"].shape[0]) if s["color"] is not None else (640, 480)
            self.view.set_camera_frustum(s["T_wc"] if key[2] else None, s["K"], size)
        self._image_overlays(s)
        self._leds(s)

    def _image_overlays(self, s):
        T, K = s["T_wc"], s["K"]
        dots, cross = [], None
        if T is not None and K is not None:
            for ob in s["detections"]:
                uv = geo.project_point(T, K, ob["center"])
                if uv:
                    dots.append((uv[0], uv[1], ob["name"], QtGui.QColor(255, 255, 255)))
            if self.goal is not None:
                cross = geo.project_point(T, K, self.goal)
        self.image.dots, self.image.cross = dots, cross
        self.image.update()

    def _leds(self, s):
        def led(name, ok, extra=""):
            self.led[name].setText(f'<span style="color:{"#43a047" if ok else "#e53935"}">●</span> {name}{extra}  ')
        led("joint_states", s["joint_age"] is not None and s["joint_age"] < 1.0)
        led("move_group", s["move_group"])
        led("camera", s["color"] is not None and s["T_wc"] is not None)
        n = len(s["detections"]) if s["det_age"] is not None and s["det_age"] < 3.0 else 0
        led("objects", s["det_age"] is not None and s["det_age"] < 3.0, f" ({n})")

    def closeEvent(self, ev):
        self._timer.stop()
        try:
            self.bridge.shutdown()
        finally:
            super().closeEvent(ev)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="no ROS: fake robot + synthetic camera")
    ap.add_argument("--urdf", help="(demo) URDF file; default: ur_description/urdf/robot_description_expanded.urdf")
    ap.add_argument("--src-dir", help="(demo) folder containing the packages (ur_description, robotiq_85_gripper) for the meshes")
    ap.add_argument("--ws", type=float, nargs=6, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="workspace box limits in metres (robot frame)")
    ap.add_argument("--speed", type=float, default=0.3, help="initial speed scaling of ArmCommander")
    ap.add_argument("--screenshot", help="(testing) save a PNG after 3 s and quit")
    args, qt_args = ap.parse_known_args(sys.argv[1:] if sys.argv[1:2] != ["--ros-args"] else [])

    app = QtWidgets.QApplication([sys.argv[0]] + qt_args)
    if args.demo:
        from ui_bridge import DemoBridge
        src = args.src_dir or os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", ".."))
        urdf = args.urdf or os.path.join(src, "ur_description", "urdf", "robot_description_expanded.urdf")
        bridge = DemoBridge(urdf, src)
    else:
        from ui_ros_bridge import RosBridge
        bridge = RosBridge(speed=args.speed)
    bridge.start()
    lo, hi = (args.ws[:3], args.ws[3:]) if args.ws else (WS_LO, WS_HI)
    win = MainWindow(bridge, lo, hi)
    win.show()
    if args.screenshot:
        def shot():
            img = win.grab().toImage()                 # widget.grab() renders the GL view badly, so paste the real GL frame
            p = QtGui.QPainter(img)
            p.drawImage(win.view.mapTo(win, QtCore.QPoint(0, 0)), win.view.grabFramebuffer())
            p.end()
            img.save(args.screenshot)
            app.quit()
        QtCore.QTimer.singleShot(3000, shot)
    rc = app.exec_()
    sys.exit(rc)


if __name__ == "__main__":
    main()
