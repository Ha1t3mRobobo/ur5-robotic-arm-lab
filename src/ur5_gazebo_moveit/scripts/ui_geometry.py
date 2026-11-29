"""Pure-numpy geometry helpers for the commander UI (no ROS, no Qt).

Frames: everything is expressed in `world` = robot base, z up, z = 0 on the table surface.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


# ----------------------------------------------------------------------------- transforms
def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def make_T(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = rpy_to_R(*rpy)
    T[:3, 3] = xyz
    return T


def axis_R(axis, q):
    """Rodrigues rotation matrix about a (not necessarily unit) axis."""
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-12:
        return np.eye(3)
    x, y, z = a / n
    c, s = np.cos(q), np.sin(q)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def quat_to_R(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_to_yaw(x, y, z, w):
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def transform_points(T, pts):
    pts = np.asarray(pts, float)
    return pts @ T[:3, :3].T + T[:3, 3]


# ----------------------------------------------------------------------------- camera
def depth_to_points(depth, K, stride=4, max_depth=3.0):
    """Back-project a depth image (metres, z-depth) to optical-frame points.

    Returns (pts Nx3, uv Nx2 int) for the valid pixels of the strided grid.
    """
    fx, cx, fy, cy = K[0], K[2], K[4], K[5]
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    z = depth[0:h:stride, 0:w:stride].astype(np.float64)
    ok = np.isfinite(z) & (z > 0.05) & (z < max_depth)
    us, vs, z = us[ok], vs[ok], z[ok]
    pts = np.stack([(us - cx) * z / fx, (vs - cy) * z / fy, z], axis=1)
    return pts, np.stack([us, vs], axis=1)


def pixel_to_point(depth, K, u, v, win=2):
    """Optical-frame point of pixel (u, v) using the median valid depth around it; None if no depth."""
    h, w = depth.shape
    u, v = int(round(u)), int(round(v))
    if not (0 <= u < w and 0 <= v < h):
        return None
    patch = depth[max(0, v - win):v + win + 1, max(0, u - win):u + win + 1]
    patch = patch[np.isfinite(patch) & (patch > 0.05)]
    if patch.size == 0:
        return None
    z = float(np.median(patch))
    return np.array([(u - K[2]) * z / K[0], (v - K[5]) * z / K[4], z])


def project_point(T_wc, K, p_world):
    """World point -> pixel (u, v) of the camera whose pose in world is T_wc; None if behind the camera."""
    pc = np.linalg.inv(T_wc) @ np.append(np.asarray(p_world, float), 1.0)
    if pc[2] <= 1e-3:
        return None
    return K[0] * pc[0] / pc[2] + K[2], K[4] * pc[1] / pc[2] + K[5]


# ----------------------------------------------------------------------------- picking
def ray_plane_z(o, d, z0) -> Optional[float]:
    if abs(d[2]) < 1e-9:
        return None
    t = (z0 - o[2]) / d[2]
    return t if t > 0 else None


def ray_obb(o, d, center, size, yaw) -> Optional[float]:
    """Ray vs box (size = full extents, rotated by yaw about z). Returns entry distance t or None."""
    c, s = np.cos(-yaw), np.sin(-yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])        # world -> box frame
    lo = o - np.asarray(center, float)
    lo, ld = R @ lo, R @ d
    half = np.asarray(size, float) / 2.0
    tmin, tmax = -np.inf, np.inf
    for i in range(3):
        if abs(ld[i]) < 1e-12:
            if abs(lo[i]) > half[i]:
                return None
            continue
        t1, t2 = (-half[i] - lo[i]) / ld[i], (half[i] - lo[i]) / ld[i]
        if t1 > t2:
            t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return None
    if tmax < 0:
        return None
    return tmin if tmin > 0 else tmax


def ray_cloud(o, d, pts, base_tol=0.010, slope=0.01) -> Optional[Tuple[float, np.ndarray]]:
    """Nearest-to-the-viewer cloud point within a thin cone around the ray. Returns (t, point)."""
    if pts is None or len(pts) == 0:
        return None
    v = pts - o
    t = v @ d
    perp = v - t[:, None] * d
    dist2 = np.einsum("ij,ij->i", perp, perp)
    tol = base_tol + slope * np.maximum(t, 0.0) * 0.1
    ok = (t > 0) & (dist2 < tol * tol)
    if not np.any(ok):
        return None
    idx = np.flatnonzero(ok)
    # nearest surface along the ray = smallest t ...
    t0 = t[idx].min()
    # ... but inside that depth window take the point closest to the ray itself (unbiased laterally)
    win = idx[t[idx] < t0 + 0.03]
    i0 = win[np.argmin(dist2[win])]
    near = win[np.linalg.norm(pts[win] - pts[i0], axis=1) < 0.008]
    return float(t[i0]), pts[near].mean(axis=0)


@dataclass
class Pick:
    point: np.ndarray
    kind: str            # "object" | "cloud" | "plane"
    label: str = ""


def pick_point(o, d, objects: List[dict], cloud, mode="surface", plane_z=0.0) -> Optional[Pick]:
    """Resolve a view ray to a 3D point.

    mode "surface": detected objects (-> their grasp centre), then the depth-camera cloud,
                    then the table plane z=0.  The closest hit along the ray wins.
    mode "plane"  : only the horizontal plane z = plane_z.
    """
    o, d = np.asarray(o, float), np.asarray(d, float)
    d = d / np.linalg.norm(d)
    if mode == "plane":
        t = ray_plane_z(o, d, plane_z)
        return None if t is None else Pick(o + t * d, "plane", f"plane z={plane_z:.2f}")
    best, best_t = None, np.inf
    for ob in objects or []:
        t = ray_obb(o, d, ob["center"], ob["size"], ob.get("yaw", 0.0))
        if t is not None and t < best_t:
            best_t, best = t, Pick(np.array(ob["center"], float), "object", ob["name"])
    hit = ray_cloud(o, d, cloud)
    # a detected object wins over the cloud unless something is clearly in front of it (e.g. the arm)
    margin = 0.04 if best is not None else 0.0
    if hit is not None and hit[0] < best_t - margin:
        best_t, best = hit[0], Pick(hit[1], "cloud", "depth point")
    if best is None:
        t = ray_plane_z(o, d, 0.0)
        if t is not None:
            best = Pick(o + t * d, "plane", "table plane")
    return best
