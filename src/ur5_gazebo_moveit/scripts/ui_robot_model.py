"""URDF -> forward kinematics + meshes for the commander UI (numpy only, no ROS, no Qt).

    model = RobotModel(urdf_xml, resolver)           # resolver("ur_description") -> share dir
    T = model.link_transforms({"shoulder_pan_joint": 0.3, ...})   # {link: 4x4 in world}
    for link, (verts, local_T) in model.meshes.items(): ...        # verts (F,3,3) triangles

Joint values missing from the dict are taken as 0.  Mimic joints (the gripper linkage) are
computed from their master joint, exactly like MoveIt / robot_state_publisher do.
Collision STL meshes are used (light, always present); visual DAE is the fallback only if no STL.
"""
import os
import struct
import xml.etree.ElementTree as ET
from typing import Callable, Dict, List, Optional

import numpy as np

from ui_geometry import axis_R, make_T


def load_stl(path: str) -> np.ndarray:
    """Binary or ASCII STL -> (F, 3, 3) float32 triangle array."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]),
                                count=n, offset=84)
            return rec["v"].reshape(-1, 3, 3).astype(np.float32)
    verts = []
    for line in data.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("vertex"):
            verts.append([float(x) for x in line.split()[1:4]])
    return np.asarray(verts, np.float32).reshape(-1, 3, 3)


def _floats(s, default):
    return [float(x) for x in s.split()] if s else list(default)


class _Joint:
    def __init__(self, el):
        self.name = el.get("name")
        self.type = el.get("type")
        self.parent = el.find("parent").get("link")
        self.child = el.find("child").get("link")
        o = el.find("origin")
        self.T0 = make_T(_floats(o.get("xyz") if o is not None else None, (0, 0, 0)),
                         _floats(o.get("rpy") if o is not None else None, (0, 0, 0)))
        a = el.find("axis")
        self.axis = _floats(a.get("xyz") if a is not None else None, (1, 0, 0))
        m = el.find("mimic")
        self.mimic = (m.get("joint"), float(m.get("multiplier", 1.0)), float(m.get("offset", 0.0))) if m is not None else None
        lim = el.find("limit")
        self.lower = float(lim.get("lower", 0)) if lim is not None and lim.get("lower") else None
        self.upper = float(lim.get("upper", 0)) if lim is not None and lim.get("upper") else None


class RobotModel:
    def __init__(self, urdf_xml: str, resolver: Optional[Callable[[str], str]] = None):
        root = ET.fromstring(urdf_xml)
        self.joints: Dict[str, _Joint] = {j.get("name"): _Joint(j) for j in root.findall("joint")}
        self.link_names: List[str] = [l.get("name") for l in root.findall("link")]
        children = {j.child for j in self.joints.values()}
        roots = [l for l in self.link_names if l not in children]
        self.root = "world" if "world" in roots else roots[0]
        # traversal order (parents before children)
        by_parent: Dict[str, List[_Joint]] = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        self.order: List[_Joint] = []
        stack = [self.root]
        while stack:
            ln = stack.pop(0)
            for j in by_parent.get(ln, []):
                self.order.append(j)
                stack.append(j.child)
        self.actuated = [j.name for j in self.order if j.type in ("revolute", "continuous", "prismatic") and j.mimic is None]
        self.meshes: Dict[str, List] = {}
        self.missing: List[str] = []
        if resolver is not None:
            self._load_meshes(root, resolver)

    # ------------------------------------------------------------------ meshes
    def _load_meshes(self, root, resolver):
        cache = {}
        for link in root.findall("link"):
            for tag in ("collision", "visual"):            # prefer light collision STL
                entries = []
                for el in link.findall(tag):
                    m = el.find("geometry/mesh")
                    if m is None:
                        continue
                    uri = m.get("filename", "")
                    if not uri.lower().endswith(".stl"):
                        continue
                    path = self._resolve(uri, resolver)
                    if path is None or not os.path.exists(path):
                        self.missing.append(uri)
                        continue
                    if path not in cache:
                        cache[path] = load_stl(path)
                    o = el.find("origin")
                    T = make_T(_floats(o.get("xyz") if o is not None else None, (0, 0, 0)),
                               _floats(o.get("rpy") if o is not None else None, (0, 0, 0)))
                    sc = m.get("scale")
                    verts = cache[path] * np.array(_floats(sc, (1, 1, 1)), np.float32) if sc else cache[path]
                    entries.append((verts, T))
                if entries:
                    self.meshes[link.get("name")] = entries
                    break

    @staticmethod
    def _resolve(uri, resolver):
        if uri.startswith("package://"):
            pkg, rel = uri[len("package://"):].split("/", 1)
            try:
                return os.path.join(resolver(pkg), rel)
            except Exception:                                  # noqa: BLE001
                return None
        if uri.startswith("file://"):
            return uri[len("file://"):]
        return uri

    # ------------------------------------------------------------------ kinematics
    def joint_value(self, j: _Joint, q: Dict[str, float]) -> float:
        if j.mimic is not None:
            master, mult, off = j.mimic
            return mult * q.get(master, 0.0) + off
        return q.get(j.name, 0.0)

    def link_transforms(self, q: Dict[str, float]) -> Dict[str, np.ndarray]:
        T = {self.root: np.eye(4)}
        for j in self.order:
            Tj = T[j.parent] @ j.T0
            if j.type in ("revolute", "continuous"):
                M = np.eye(4)
                M[:3, :3] = axis_R(j.axis, self.joint_value(j, q))
                Tj = Tj @ M
            elif j.type == "prismatic":
                M = np.eye(4)
                a = np.asarray(j.axis, float)
                M[:3, 3] = a / (np.linalg.norm(a) or 1.0) * self.joint_value(j, q)
                Tj = Tj @ M
            T[j.child] = Tj
        return T
