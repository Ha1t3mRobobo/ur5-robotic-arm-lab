#!/usr/bin/env python3
"""Record /joint_states + TCP pose during a run and turn them into plots, CSV and a summary.

Usage (see pick_place_demo.py):
    rec = ExperimentRecorder()          # starts recording in a background thread
    rec.mark("above cube")              # optional: label the start of a phase
    ...
    rec.save("~/robotic_arm/experiments/pickandplace_demo")   # makes run_<date>/ with everything
    rec.shutdown()

Optional (used by ee_jog_ui.py):
    ExperimentRecorder(tcp_provider=f, command_provider=g)
      f() -> 4x4 tip pose or None      (used instead of TF when it returns something)
      g() -> dict(live, mode, target_xyz, setpoint_xyz, cmd_q) or None   -> "live follow" tracking plots
    rec.save(base_dir, label="name")  -> run_<date>_name/

Output of save():  run_YYYY-MM-DD_HH-MM-SS/
    01_joint_positions.png   02_joint_velocities.png   03_joint_accelerations.png
    04_joint_torques.png     05_tcp_trajectory.png     06_gripper.png
    07_tracking_tcp.png      08_tracking_joints.png    (only when live follow was used)
    joint_states.csv  tcp_pose.csv  commands.csv  summary.txt
Velocity comes from the controller state, acceleration is the numerical derivative of velocity
(smoothed), torque is the `effort` of each joint (needs the effort state interface, already
added to the ros2_control xacro of this package).
"""
import csv
import datetime
import os
import threading

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformListener

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
GRIPPER_JOINT = "robotiq_85_left_knuckle_joint"
BASE_FRAME, TCP_FRAME = "world", "robotiq_85_tcp"


def _smooth(y, win=9):
    if len(y) < win:
        return y
    k = np.ones(win) / win
    pad = win // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(yp, k, mode="valid")


class ExperimentRecorder(Node):
    def __init__(self, tcp_provider=None, command_provider=None):
        super().__init__("experiment_recorder",
                         parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self._lock = threading.Lock()
        self.js = []      # (t, {joint: (pos, vel, eff)})
        self.tcp = []     # (t, x, y, z)
        self.marks = []   # (t, label)
        self.cmd = []     # (t, mode, target xyz, setpoint xyz, commanded joints)  while live follow is on
        self._tcp_provider, self._cmd_provider = tcp_provider, command_provider
        self._t0 = None
        self.create_subscription(JointState, "/joint_states", self._on_js, 50)
        self._tf_buf = Buffer()
        self._tf = TransformListener(self._tf_buf, self)
        self.create_timer(0.05, self._on_tcp)      # 20 Hz
        self._exec = SingleThreadedExecutor()
        self._exec.add_node(self)
        self._thread = threading.Thread(target=self._exec.spin, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ callbacks
    def _now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_js(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if t == 0.0:
            return
        row = {}
        for i, n in enumerate(msg.name):
            p = msg.position[i] if i < len(msg.position) else np.nan
            v = msg.velocity[i] if i < len(msg.velocity) else np.nan
            e = msg.effort[i] if i < len(msg.effort) else np.nan
            row[n] = (p, v, e)
        with self._lock:
            if self._t0 is None:
                self._t0 = t
            self.js.append((t, row))

    def _on_tcp(self):
        xyz = None
        if self._tcp_provider is not None:
            try:
                T = self._tcp_provider()
                if T is not None:
                    xyz = (float(T[0, 3]), float(T[1, 3]), float(T[2, 3]))
            except Exception:                                   # noqa: BLE001
                xyz = None
        if xyz is None:
            try:
                tf = self._tf_buf.lookup_transform(BASE_FRAME, TCP_FRAME, rclpy.time.Time())
                tr = tf.transform.translation
                xyz = (tr.x, tr.y, tr.z)
            except Exception:                                   # noqa: BLE001
                xyz = None
        now = self._now()
        row = None
        if self._cmd_provider is not None:
            try:
                d = self._cmd_provider()
                if d and d.get("live"):
                    nan3, nan6 = [np.nan] * 3, [np.nan] * 6
                    row = [now, 0.0 if d.get("mode") == "cartesian" else 1.0]
                    row += list(d.get("target_xyz") if d.get("target_xyz") is not None else nan3)
                    row += list(d.get("setpoint_xyz") if d.get("setpoint_xyz") is not None else nan3)
                    row += list(d.get("cmd_q") if d.get("cmd_q") is not None else nan6)
            except Exception:                                   # noqa: BLE001
                row = None
        with self._lock:
            if xyz is not None:
                self.tcp.append((now, *xyz))
            if row is not None:
                self.cmd.append(tuple(row))

    def mark(self, label):
        with self._lock:
            self.marks.append((self._now(), label))

    # ------------------------------------------------------------ data
    def _arrays(self):
        with self._lock:
            js, tcp, marks, t0 = list(self.js), list(self.tcp), list(self.marks), self._t0
        if not js:
            raise RuntimeError("no /joint_states received - is the simulation running?")
        t = np.array([r[0] for r in js])
        keep = np.concatenate([[True], np.diff(t) > 1e-6])     # strictly increasing time
        t = t[keep]
        js = [r for r, k in zip(js, keep) if k]
        names = [n for n in ARM_JOINTS + [GRIPPER_JOINT] if n in js[0][1]]
        data = {n: np.array([r[1].get(n, (np.nan,) * 3) for r in js]) for n in names}  # (N,3)
        tcp_a = np.array(tcp) if tcp else np.zeros((0, 4))
        return t - t0, names, data, tcp_a, [(m[0] - t0, m[1]) for m in marks]

    def _cmd_array(self):
        with self._lock:
            rows, t0 = list(self.cmd), self._t0
        a = np.array(rows, float) if rows else np.zeros((0, 14))
        if len(a) and t0 is not None:
            a[:, 0] -= t0
        return a

    # ------------------------------------------------------------ output
    def save(self, base_dir, label=""):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t, names, data, tcp, marks = self._arrays()
        stamp = datetime.datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S") + (f"_{label}" if label else "")
        out = os.path.join(os.path.expanduser(base_dir), stamp)
        os.makedirs(out, exist_ok=True)
        arm = [n for n in names if n in ARM_JOINTS]
        short = {n: n.replace("_joint", "") for n in names}

        pos = {n: data[n][:, 0] for n in names}
        vel = {n: data[n][:, 1] for n in names}
        eff = {n: data[n][:, 2] for n in names}
        acc = {n: np.gradient(_smooth(vel[n]), t) for n in names}
        acc = {n: _smooth(a, 5) for n, a in acc.items()}

        def decorate(ax, ylabel, title=None):
            ymin, ymax = ax.get_ylim()
            for mt, label in marks:
                ax.axvline(mt, color="gray", ls=":", lw=0.8)
                ax.text(mt, ymax, label, rotation=90, va="top", ha="right", fontsize=6, color="gray")
            ax.set_xlabel("time [s] (sim)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            if title:
                ax.set_title(title)

        def joint_plot(fname, series, ylabel, title, limit=None):
            fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 2]})
            for n in arm:
                axs[0].plot(t, series[n], label=short[n], lw=1.2)
            axs[0].legend(ncol=6, fontsize=8, loc="upper center")
            decorate(axs[0], ylabel, title)
            # per-joint magnitude (bar of peak) in the lower panel
            for n in arm:
                axs[1].plot(t, np.abs(series[n]), lw=1.0)
            decorate(axs[1], "|" + ylabel.split("[")[0].strip() + "|  " + "[" + ylabel.split("[")[-1])
            fig.tight_layout()
            fig.savefig(os.path.join(out, fname), dpi=130)
            plt.close(fig)

        joint_plot("01_joint_positions.png", pos, "position [rad]", "Joint positions")
        joint_plot("02_joint_velocities.png", vel, "velocity [rad/s]", "Joint velocities")
        joint_plot("03_joint_accelerations.png", acc, "acceleration [rad/s^2]",
                   "Joint accelerations (derivative of velocity, smoothed)")

        has_effort = any(np.nanmax(np.abs(eff[n])) > 1e-9 for n in arm if not np.all(np.isnan(eff[n])))
        if has_effort:
            joint_plot("04_joint_torques.png", eff, "torque [N.m]", "Joint torques (effort)")

        # gripper
        if GRIPPER_JOINT in names:
            fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
            axs[0].plot(t, pos[GRIPPER_JOINT], color="tab:red")
            decorate(axs[0], "knuckle angle [rad]", "Gripper (0 = open, 0.804 = closed)")
            axs[1].plot(t, eff[GRIPPER_JOINT], color="tab:purple", label="effort")
            axs[1].plot(t, vel[GRIPPER_JOINT], color="tab:green", label="velocity", lw=0.8)
            axs[1].legend(fontsize=8)
            decorate(axs[1], "effort [N.m] / velocity [rad/s]")
            fig.tight_layout()
            fig.savefig(os.path.join(out, "06_gripper.png"), dpi=130)
            plt.close(fig)

        # TCP
        speed = None
        if len(tcp) > 5:
            tt = tcp[:, 0] - (self._t0 if self._t0 else tcp[0, 0])
            xyz = tcp[:, 1:4]
            speed = np.linalg.norm(np.gradient(_smooth_cols(xyz), tt, axis=0), axis=1)
            fig = plt.figure(figsize=(14, 9))
            ax1 = fig.add_subplot(2, 2, 1)
            for i, lab in enumerate("xyz"):
                ax1.plot(tt, xyz[:, i], label=lab)
            ax1.legend()
            decorate(ax1, "TCP position [m]", "End-effector position (frame: world = robot base)")
            ax2 = fig.add_subplot(2, 2, 2)
            ax2.plot(tt, speed, color="tab:orange")
            decorate(ax2, "TCP speed [m/s]", "End-effector speed")
            ax3 = fig.add_subplot(2, 2, 3)
            ax3.plot(xyz[:, 0], xyz[:, 1], lw=1.2)
            ax3.plot(xyz[0, 0], xyz[0, 1], "go", label="start")
            ax3.plot(xyz[-1, 0], xyz[-1, 1], "rs", label="end")
            ax3.set_aspect("equal"); ax3.grid(alpha=0.3); ax3.legend()
            ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_title("Top view (XY)")
            ax4 = fig.add_subplot(2, 2, 4)
            ax4.plot(xyz[:, 0], xyz[:, 2], lw=1.2)
            ax4.set_aspect("equal"); ax4.grid(alpha=0.3)
            ax4.set_xlabel("x [m]"); ax4.set_ylabel("z [m]"); ax4.set_title("Side view (XZ), z=0 is the table")
            fig.tight_layout()
            fig.savefig(os.path.join(out, "05_tcp_trajectory.png"), dpi=130)
            plt.close(fig)

        # live-follow tracking (only when the GUI streamed commands)
        cmd = self._cmd_array()
        track_lines = []
        if len(cmd) > 5:
            tc, mode = cmd[:, 0], cmd[:, 1]
            cq = cmd[:, 8:14]
            okq = ~np.isnan(cq).any(axis=1)
            if okq.sum() > 5 and len(arm) == 6:
                fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
                errs = []
                for k, n in enumerate(ARM_JOINTS):
                    act = np.interp(tc[okq], t, pos[n])
                    tg, cg, ag, eg = _gapped(tc[okq], cq[okq, k], act, np.degrees(cq[okq, k] - act))
                    axs[0].plot(tg, cg, color=f"C{k}", lw=1.2, label=short[n])
                    axs[0].plot(tg, ag, color=f"C{k}", lw=1.0, ls="--")
                    axs[1].plot(tg, eg, color=f"C{k}", lw=1.0)
                    errs.append(np.abs(cq[okq, k] - act))
                axs[0].legend(ncol=6, fontsize=8, loc="upper center")
                decorate(axs[0], "joint angle [rad]   (solid = command, dashed = actual)", "Live follow: joint command vs actual")
                decorate(axs[1], "command - actual [deg]")
                fig.tight_layout()
                fig.savefig(os.path.join(out, "08_tracking_joints.png"), dpi=130)
                plt.close(fig)
                e = np.degrees(np.array(errs))
                track_lines.append(f"live joints: max |command - actual| {e.max():.2f} deg, rms {np.sqrt(np.mean(e ** 2)):.2f} deg")
            m = (mode == 0) & ~np.isnan(cmd[:, 2:8]).any(axis=1)
            if m.sum() > 5 and len(tcp) > 5:
                tt_ = tcp[:, 0] - (self._t0 if self._t0 else tcp[0, 0])
                act = np.stack([np.interp(tc[m], tt_, tcp[:, 1 + i]) for i in range(3)], axis=1)
                tgt, sp = cmd[m, 2:5], cmd[m, 5:8]
                fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
                e_sp, e_tg = np.linalg.norm(act - sp, axis=1) * 1000, np.linalg.norm(act - tgt, axis=1) * 1000
                tg, tgg, spg, actg, esg, etg = _gapped(tc[m], tgt, sp, act, e_sp, e_tg)
                for i, lab in enumerate("xyz"):
                    axs[0].plot(tg, tgg[:, i], color=f"C{i}", lw=0.8, ls=":", label=f"{lab} target")
                    axs[0].plot(tg, spg[:, i], color=f"C{i}", lw=1.2, label=f"{lab} setpoint")
                    axs[0].plot(tg, actg[:, i], color=f"C{i}", lw=1.0, ls="--", label=f"{lab} actual")
                axs[0].legend(ncol=3, fontsize=7, loc="upper center")
                decorate(axs[0], "tip position [m]", "Live follow (Cartesian): target / setpoint / actual")
                axs[1].plot(tg, esg, color="tab:red", label="|actual - setpoint|  (following error)")
                axs[1].plot(tg, etg, color="tab:blue", label="|actual - target|  (distance to goal)")
                axs[1].legend(fontsize=8)
                decorate(axs[1], "[mm]")
                fig.tight_layout()
                fig.savefig(os.path.join(out, "07_tracking_tcp.png"), dpi=130)
                plt.close(fig)
                track_lines.append(f"live tip: max following error {e_sp.max():.1f} mm, rms {np.sqrt(np.mean(e_sp ** 2)):.1f} mm")

        # CSV
        if len(cmd):
            with open(os.path.join(out, "commands.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "mode(0=cart,1=joint)", "target_x", "target_y", "target_z", "setpoint_x", "setpoint_y",
                            "setpoint_z"] + [f"cmd_{short[n]}" for n in ARM_JOINTS])
                for r in cmd:
                    w.writerow([f"{r[0]:.4f}"] + [f"{v:.5f}" for v in r[1:]])
        with open(os.path.join(out, "joint_states.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t"] + [f"{short[n]}_{k}" for n in names for k in ("pos", "vel", "eff", "acc")])
            for i in range(len(t)):
                row = [f"{t[i]:.4f}"]
                for n in names:
                    row += [f"{pos[n][i]:.5f}", f"{vel[n][i]:.5f}", f"{eff[n][i]:.5f}", f"{acc[n][i]:.5f}"]
                w.writerow(row)
        if len(tcp):
            with open(os.path.join(out, "tcp_pose.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "x", "y", "z"])
                for r in tcp:
                    w.writerow([f"{r[0] - (self._t0 or 0):.4f}"] + [f"{v:.5f}" for v in r[1:]])

        # summary
        lines = [f"Run saved {stamp}", f"duration: {t[-1]:.1f} s (sim), {len(t)} joint_state samples", ""]
        lines.append(f"{'joint':<16}{'max |vel|':>11}{'max |acc|':>12}{'max |torque|':>14}{'rms torque':>12}")
        for n in arm:
            e = eff[n]
            mt = np.nanmax(np.abs(e)) if not np.all(np.isnan(e)) else float("nan")
            rms = np.sqrt(np.nanmean(e ** 2)) if not np.all(np.isnan(e)) else float("nan")
            lines.append(f"{short[n]:<16}{np.nanmax(np.abs(vel[n])):>11.3f}{np.nanmax(np.abs(acc[n])):>12.3f}"
                         f"{mt:>14.3f}{rms:>12.3f}")
        lines.append("units: rad/s, rad/s^2, N.m")
        if speed is not None:
            lines.append(f"TCP: max speed {speed.max():.3f} m/s, path length "
                         f"{np.sum(np.linalg.norm(np.diff(tcp[:, 1:4], axis=0), axis=1)):.3f} m")
        lines += track_lines
        if not has_effort:
            lines.append("NOTE: no torque data (effort was empty/zero) -> 04_joint_torques.png not created.")
        if marks:
            lines += ["", "phases (sim time):"] + [f"  {mt:7.2f} s  {lab}" for mt, lab in marks]
        text = "\n".join(lines)
        with open(os.path.join(out, "summary.txt"), "w") as f:
            f.write(text + "\n")
        self.get_logger().info(f"results saved in {out}")
        print(text)
        return out

    def shutdown(self):
        self._exec.shutdown()
        self.destroy_node()


def _gapped(tv, *arrs, gap=0.3):
    """Insert NaN where the samples have a time gap, so plots do not join separate live-follow periods."""
    idx = np.flatnonzero(np.diff(tv) > gap) + 1
    return [np.insert(np.asarray(a, float), idx, np.nan, axis=0) for a in (tv,) + arrs]


def _smooth_cols(a, win=5):
    return np.stack([_smooth(a[:, i], win) for i in range(a.shape[1])], axis=1)