"""Qt widgets of the commander UI: 3D scene view (pyqtgraph.opengl) and the camera image panel."""
import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5 import QtCore, QtGui, QtWidgets

from ui_geometry import make_T, rpy_to_R


def _headlight_shader():
    """Soft 'headlight + key light' shading so that every side of the robot stays readable."""
    from pyqtgraph.opengl.shaders import FragmentShader, ShaderProgram, VertexShader
    return ShaderProgram("headlight", [
        VertexShader("""
            varying vec3 normal;
            void main() {
                normal = normalize(gl_NormalMatrix * gl_Normal);
                gl_FrontColor = gl_Color;
                gl_BackColor = gl_Color;
                gl_Position = ftransform();
            }"""),
        FragmentShader("""
            varying vec3 normal;
            void main() {
                float head = abs(normal.z);
                float key = max(dot(normal, normalize(vec3(-0.5, 0.6, 0.7))), 0.0);
                float k = clamp(0.30 + 0.45 * head + 0.35 * key, 0.0, 1.0);
                gl_FragColor = vec4(gl_Color.rgb * k, gl_Color.a);
            }""")])


def qmat(T):
    return pg.Transform3D(np.asarray(T, float).tolist())


def _unit_box():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return gl.MeshData(vertexes=v, faces=f)


def _box_T(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    T = np.eye(4)
    T[0, 0], T[1, 1], T[2, 2] = (hi - lo)
    T[:3, 3] = lo
    return T


def _box_edges(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return np.array([c[i] for p in pairs for i in p])


LINK_COLORS = {"robotiq": (0.22, 0.22, 0.25, 1.0), "base": (0.30, 0.34, 0.42, 1.0),
               "wrist": (0.35, 0.45, 0.62, 1.0)}
ARM_COLOR = (0.55, 0.68, 0.88, 1.0)
OBJ_COLORS = {"red": (0.9, 0.1, 0.1), "green": (0.1, 0.7, 0.1), "blue": (0.1, 0.2, 0.9),
              "yellow": (0.95, 0.8, 0.1), "orange": (1.0, 0.5, 0.0)}


def link_color(name):
    for k, c in LINK_COLORS.items():
        if name.startswith(k) or k in name:
            return c
    return ARM_COLOR


class Viewer3D(gl.GLViewWidget):
    """3D scene: robot, table, workspace box (translucent), depth cloud, detected objects, goal."""
    clicked = QtCore.pyqtSignal(float, float)        # widget pixel of a left click (not a drag)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor(pg.mkColor(34, 38, 46))
        self.setCameraPosition(pos=pg.Vector(0.40, 0.0, 0.45), distance=2.3, elevation=25, azimuth=205)
        self.opts["fov"] = 45
        self._press = None
        self.robot_items = {}
        self.object_items = []
        self._robot_shader = None
        self._unit_box = _unit_box()

        self.addItem(gl.GLAxisItem(size=pg.Vector(0.15, 0.15, 0.15)))
        # table (top face a hair below z = 0 so that cloud points / objects do not z-fight with it)
        self.table = gl.GLMeshItem(meshdata=self._unit_box, smooth=False, color=(0.50, 0.40, 0.30, 1.0),
                                   shader=None, glOptions="opaque")
        self.table.setTransform(qmat(_box_T((-0.25, -0.45, -0.044), (0.95, 0.45, -0.004))))
        self.addItem(self.table)
        self.tray = gl.GLLinePlotItem(pos=_box_edges((0.34, -0.41, 0.0), (0.56, -0.19, 0.05)),
                                      color=(0.3, 0.55, 1.0, 1.0), width=2, mode="lines")
        self.tray.setData(pos=_box_edges((0.34, -0.41, 0.0), (0.56, -0.19, 0.05)), color=(0.3, 0.55, 1.0, 1.0))
        self.addItem(self.tray)

        # workspace box (allowed region for goals)
        self.ws_mesh = gl.GLMeshItem(meshdata=self._unit_box, smooth=False, color=(0.2, 0.75, 0.9, 0.5),
                                     shader=None, glOptions="translucent")
        self.ws_mesh.setDepthValue(20)
        self.ws_edges = gl.GLLinePlotItem(width=2, mode="lines", color=(0.3, 0.9, 1.0, 1.0))
        self.ws_edges.setDepthValue(21)
        self.addItem(self.ws_mesh)
        self.addItem(self.ws_edges)
        self.ws_lo, self.ws_hi, self.ws_rgba = (0.2, -0.4, 0.02), (0.7, 0.4, 0.4), (0.2, 0.75, 0.9, 0.5)
        self.set_workspace(self.ws_lo, self.ws_hi, self.ws_rgba)

        # horizontal pick plane (shown in "plane" pick mode)
        self.plane = gl.GLMeshItem(meshdata=self._unit_box, smooth=False, color=(1.0, 0.8, 0.2, 0.35),
                                   shader=None, glOptions="translucent")
        self.plane.setDepthValue(19)
        self.plane.setVisible(False)
        self.addItem(self.plane)

        # depth cloud
        self.cloud = gl.GLScatterPlotItem(pos=np.zeros((1, 3)), color=(1, 1, 1, 1), size=2.5, pxMode=True,
                                          glOptions="opaque")
        self.cloud.setDepthValue(30)      # drawn last: pyqtgraph's scatter item leaves its colour-array state enabled
        self.addItem(self.cloud)

        # camera frustum
        self.frustum = gl.GLLinePlotItem(width=1, mode="lines", color=(0.8, 0.8, 0.8, 0.6))
        self.addItem(self.frustum)

        # goal marker + TCP marker
        sph = gl.MeshData.sphere(rows=8, cols=16, radius=0.014)
        self.goal_sphere = gl.GLMeshItem(meshdata=sph, smooth=True, color=(0.2, 1.0, 0.3, 1), shader="shaded")
        self.goal_line = gl.GLLinePlotItem(width=2, mode="lines", color=(0.2, 1.0, 0.3, 0.9))
        self.goal_sphere.setVisible(False)
        self.goal_line.setVisible(False)
        self.addItem(self.goal_sphere)
        self.addItem(self.goal_line)
        self.tcp_sphere = gl.GLMeshItem(meshdata=gl.MeshData.sphere(rows=6, cols=12, radius=0.008),
                                        smooth=True, color=(1.0, 0.9, 0.1, 1), shader="shaded")
        self.addItem(self.tcp_sphere)

    # ------------------------------------------------------------------ rays / clicks
    def ray_at(self, x, y):
        """World-space ray (origin, unit direction) through widget pixel (x, y)."""
        w, h = max(self.width(), 1), max(self.height(), 1)
        proj = self.projectionMatrix()      # full viewport (works with pyqtgraph 0.13 and 0.14)
        inv, ok = (proj * self.viewMatrix()).inverted()

        def unproject(zn):
            p = inv.map(QtGui.QVector4D(2.0 * x / w - 1.0, 1.0 - 2.0 * y / h, zn, 1.0))
            return np.array([p.x(), p.y(), p.z()]) / p.w()
        n, f = unproject(-1.0), unproject(1.0)
        d = f - n
        return n, d / np.linalg.norm(d)

    def project(self, p):
        """World point -> widget pixel (x, y) (used by tests / overlays)."""
        w, h = max(self.width(), 1), max(self.height(), 1)
        proj = self.projectionMatrix()      # full viewport (works with pyqtgraph 0.13 and 0.14)
        q = (proj * self.viewMatrix()).map(QtGui.QVector4D(float(p[0]), float(p[1]), float(p[2]), 1.0))
        return (q.x() / q.w() + 1.0) * w / 2.0, (1.0 - q.y() / q.w()) * h / 2.0

    def mousePressEvent(self, ev):
        self._press = (ev.pos().x(), ev.pos().y()) if ev.button() == QtCore.Qt.LeftButton else None
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._press is not None and ev.button() == QtCore.Qt.LeftButton:
            if abs(ev.pos().x() - self._press[0]) < 4 and abs(ev.pos().y() - self._press[1]) < 4:
                self.clicked.emit(float(ev.pos().x()), float(ev.pos().y()))
        self._press = None
        super().mouseReleaseEvent(ev)

    # ------------------------------------------------------------------ robot
    def set_robot(self, model):
        if self._robot_shader is None:
            try:
                self._robot_shader = _headlight_shader()
            except Exception:                                      # noqa: BLE001
                self._robot_shader = "shaded"
        for it in self.robot_items.values():
            for i in it:
                self.removeItem(i)
        self.robot_items = {}
        for link, entries in model.meshes.items():
            items = []
            for verts, T in entries:
                md = gl.MeshData(vertexes=np.asarray(verts, np.float32))
                it = gl.GLMeshItem(meshdata=md, smooth=False, color=link_color(link), shader=self._robot_shader or "shaded",
                                   glOptions="opaque")
                items.append((it, T))
                self.addItem(it)
            self.robot_items[link] = items

    def update_robot(self, link_T):
        for link, items in self.robot_items.items():
            if link in link_T:
                for it, T0 in items:
                    it.setTransform(qmat(link_T[link] @ T0))

    def set_robot_visible(self, v):
        for items in self.robot_items.values():
            for it, _ in items:
                it.setVisible(v)

    # ------------------------------------------------------------------ workspace / plane
    def set_workspace(self, lo, hi, rgba=None):
        self.ws_lo, self.ws_hi = tuple(lo), tuple(hi)
        if rgba is not None:
            self.ws_rgba = tuple(rgba)
        self.ws_mesh.setTransform(qmat(_box_T(lo, hi)))
        self.ws_mesh.setColor(self.ws_rgba)
        self.ws_edges.setData(pos=_box_edges(lo, hi), color=(*self.ws_rgba[:3], 1.0))

    def set_plane(self, z, visible):
        lo, hi = self.ws_lo, self.ws_hi
        self.plane.setTransform(qmat(_box_T((lo[0], lo[1], z - 0.0005), (hi[0], hi[1], z + 0.0005))))
        self.plane.setVisible(visible)

    # ------------------------------------------------------------------ dynamic content
    def set_cloud(self, pts, rgb):
        if pts is None or len(pts) == 0:
            self.cloud.setData(pos=np.zeros((1, 3)), color=(0, 0, 0, 0))
            return
        col = np.ones((len(pts), 4), np.float32)
        col[:, :3] = rgb if rgb is not None else 0.8
        self.cloud.setData(pos=pts.astype(np.float32), color=col)

    def set_objects(self, objects, show_labels=True):
        for it in self.object_items:
            self.removeItem(it)
        self.object_items = []
        for ob in objects or []:
            name = ob["name"]
            color = OBJ_COLORS.get(name.split("_")[0], (0.7, 0.7, 0.7))
            sx, sy, sz = ob["size"]
            c = np.asarray(ob["center"], float)
            T = make_T(c)
            T[:3, :3] = rpy_to_R(0, 0, ob.get("yaw", 0.0))
            if name.endswith("cylinder"):
                md = gl.MeshData.cylinder(rows=1, cols=20, radius=[0.5, 0.5], length=1.0)
                S = np.diag([sx, sy, sz, 1.0])
                S[2, 3] = -sz / 2
            else:
                md = gl.MeshData(vertexes=np.array([[x - .5, y - .5, z - .5] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float),
                                 faces=self._unit_box.faces())
                S = np.diag([sx, sy, sz, 1.0])
            it = gl.GLMeshItem(meshdata=md, smooth=False, color=(*color, 0.55), shader=None, glOptions="translucent")
            it.setTransform(qmat(T @ S))
            it.setDepthValue(10)
            self.addItem(it)
            self.object_items.append(it)
            if show_labels:
                try:
                    lab = gl.GLTextItem(pos=(c[0], c[1], c[2] + sz / 2 + 0.03), text=name, color=(255, 255, 255, 255))
                    self.addItem(lab)
                    self.object_items.append(lab)
                except Exception:                                  # noqa: BLE001  (older pyqtgraph)
                    pass

    def set_goal(self, p, ok, tip_dir_down=True):
        if p is None:
            self.goal_sphere.setVisible(False)
            self.goal_line.setVisible(False)
            return
        col = (0.2, 1.0, 0.3, 1.0) if ok else (1.0, 0.25, 0.2, 1.0)
        T = np.eye(4)
        T[:3, 3] = p
        self.goal_sphere.setTransform(qmat(T))
        self.goal_sphere.setColor(col)
        p = np.asarray(p, float)
        top = p + [0, 0, 0.14]
        a = 0.02
        pts = [p, top, p, [p[0], p[1], 0.0],
               p, p + [a, 0, a], p, p + [-a, 0, a], p, p + [0, a, a], p, p + [0, -a, a]]
        self.goal_line.setData(pos=np.array(pts, float), color=col)
        self.goal_sphere.setVisible(True)
        self.goal_line.setVisible(True)

    def set_tcp(self, p):
        T = np.eye(4)
        T[:3, 3] = p
        self.tcp_sphere.setTransform(qmat(T))

    def set_camera_frustum(self, T_wc, K, size, depth=0.35):
        if T_wc is None or K is None:
            self.frustum.setVisible(False)
            return
        w, h = size
        corners = [((u - K[2]) / K[0] * depth, (v - K[5]) / K[4] * depth, depth) for u, v in ((0, 0), (w, 0), (w, h), (0, h))]
        pts_c = np.array([[0, 0, 0]] + corners, float)
        pw = pts_c @ T_wc[:3, :3].T + T_wc[:3, 3]
        lines = [pw[0], pw[1], pw[0], pw[2], pw[0], pw[3], pw[0], pw[4], pw[1], pw[2], pw[2], pw[3], pw[3], pw[4], pw[4], pw[1]]
        self.frustum.setData(pos=np.array(lines))
        self.frustum.setVisible(True)


class ImagePanel(QtWidgets.QWidget):
    """RGB camera image; a click emits the image pixel (u, v). Overlays: labelled dots + goal cross."""
    clicked = QtCore.pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._img = None
        self.dots = []          # (u, v, text, QColor)
        self.cross = None       # (u, v)
        self.last_click = None
        self.setCursor(QtCore.Qt.CrossCursor)

    def set_image(self, rgb):
        if rgb is None:
            self._img = None
        else:
            rgb = np.ascontiguousarray(rgb)
            h, w, _ = rgb.shape
            self._img = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
        self.update()

    def _rect(self):
        if self._img is None:
            return None
        iw, ih = self._img.width(), self._img.height()
        s = min(self.width() / iw, self.height() / ih)
        w, h = iw * s, ih * s
        return QtCore.QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), s

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(20, 22, 26))
        r = self._rect()
        if r is None:
            p.setPen(QtGui.QColor(160, 160, 160))
            p.drawText(self.rect(), QtCore.Qt.AlignCenter, "no camera image")
            return
        rect, s = r
        p.drawImage(rect, self._img)
        p.setRenderHint(QtGui.QPainter.Antialiasing)

        def tp(u, v):
            return QtCore.QPointF(rect.left() + u * s, rect.top() + v * s)
        for u, v, text, col in self.dots:
            p.setPen(QtGui.QPen(col, 2))
            p.drawEllipse(tp(u, v), 5, 5)
            p.drawText(tp(u, v) + QtCore.QPointF(7, -6), text)
        for pt, col in ((self.cross, QtGui.QColor(60, 255, 90)), (self.last_click, QtGui.QColor(255, 220, 40))):
            if pt is not None:
                c = tp(*pt)
                p.setPen(QtGui.QPen(col, 2))
                p.drawLine(c + QtCore.QPointF(-10, 0), c + QtCore.QPointF(10, 0))
                p.drawLine(c + QtCore.QPointF(0, -10), c + QtCore.QPointF(0, 10))

    def mousePressEvent(self, ev):
        r = self._rect()
        if r is None or ev.button() != QtCore.Qt.LeftButton:
            return
        rect, s = r
        u, v = (ev.pos().x() - rect.left()) / s, (ev.pos().y() - rect.top()) / s
        if 0 <= u < self._img.width() and 0 <= v < self._img.height():
            self.last_click = (u, v)
            self.update()
            self.clicked.emit(u, v)
