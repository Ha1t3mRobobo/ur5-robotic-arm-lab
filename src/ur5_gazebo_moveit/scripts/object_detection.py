#!/usr/bin/env python3
"""ROS-free core of the table-top object detector (numpy + OpenCV only).

Input : RGB image, depth image (metres, z-depth), camera intrinsics, camera pose in the
        `world` frame (= robot base, z = 0 on the table surface).
Output: list of Detection (colour, shape, centre x/y/z in `world`, size, yaw).

Method (works because the camera is fixed and the table plane is known):
  1. back-project every pixel to a 3D point and express it in `world`
  2. object mask = points higher than `min_height` above the table, inside the workspace ROI
  3. connected components -> one blob per object (blobs that are too big/small are dropped,
     e.g. the place tray or the robot arm)
  4. top face = points of the blob within `top_band` of its highest point
     -> centre x/y, top z, footprint (minAreaRect), yaw
  5. colour from the mean hue of the blob, shape from how well the footprint fills its rectangle
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    color: str
    shape: str            # "box" or "cylinder"
    x: float              # centre of the top face, world frame [m]
    y: float
    z_top: float          # height of the top face above the table [m]
    size_xy: Tuple[float, float]   # footprint (long side, short side) [m]; cylinder: (diameter, diameter)
    yaw: float            # rad, orientation of the long side (box); 0 for a cylinder
    n_points: int
    px: Tuple[int, int]   # pixel (u, v) of the blob centre, for drawing

    @property
    def name(self) -> str:
        return f"{self.color}_{self.shape}"

    @property
    def center_z(self) -> float:
        """Centre height of an upright object standing on the table (good grasp height)."""
        return self.z_top / 2.0


# OpenCV hue is 0..179 (degrees / 2).  Pure colours of the world:
#   red ~0, orange ~15, yellow ~25, green ~60, blue ~115
HUE_RANGES = [("red", 0, 7), ("orange", 7, 20), ("yellow", 20, 38), ("green", 38, 90),
              ("blue", 90, 135), ("red", 165, 180)]


def hue_to_color(h: float, s: float) -> str:
    if s < 40:
        return "gray"
    for name, lo, hi in HUE_RANGES:
        if lo <= h < hi:
            return name
    return "unknown"


def quat_to_matrix(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_to_T(tx, ty, tz, qx, qy, qz, qw):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(qx, qy, qz, qw)
    T[:3, 3] = (tx, ty, tz)
    return T


def deproject(depth: np.ndarray, K, T_world_cam: np.ndarray) -> np.ndarray:
    """(H, W) z-depth -> (H, W, 3) points in the world frame.  Invalid depth -> NaN.
    Camera frame = optical convention (x right, y down, z forward)."""
    h, w = depth.shape
    fx, fy, cx, cy = K[0], K[4], K[2], K[5]
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    z = depth.astype(np.float64)
    z = np.where(np.isfinite(z) & (z > 0.0), z, np.nan)
    pts_cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
    return pts_cam @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]


def detect_objects(rgb: np.ndarray, depth: np.ndarray, K, T_world_cam: np.ndarray,
                   table_z: float = 0.0, min_height: float = 0.015,
                   roi_x=(0.12, 0.85), roi_y=(-0.43, 0.43),
                   min_size: float = 0.015, max_size: float = 0.12,
                   top_band: float = 0.008, min_points: int = 60,
                   edge_jump: float = 0.012) -> List[Detection]:
    """rgb: (H, W, 3) uint8 in RGB order."""
    P = deproject(depth, K, T_world_cam)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2] - table_z
    with np.errstate(invalid="ignore"):
        mask = (Z > min_height) & (X > roi_x[0]) & (X < roi_x[1]) & (Y > roi_y[0]) & (Y < roi_y[1])

    # Cut the mask along depth discontinuities so that an object standing next to another one
    # (or next to the tray wall) is not merged with it into a single blob.
    Zs = cv2.medianBlur(np.nan_to_num(Z, nan=0.0).astype(np.float32), 5)
    jx = np.abs(np.diff(Zs, axis=1)) > edge_jump
    jy = np.abs(np.diff(Zs, axis=0)) > edge_jump
    edge = np.zeros(mask.shape, bool)
    edge[:, 1:] |= jx
    edge[:, :-1] |= jx
    edge[1:, :] |= jy
    edge[:-1, :] |= jy
    mask = mask & ~edge
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    out: List[Detection] = []
    for lab in range(1, n):
        sel = labels == lab
        if sel.sum() < min_points:
            continue
        z_ref = float(np.percentile(Z[sel], 90))
        top = sel & (Z > z_ref - top_band)
        if top.sum() < 15:
            continue
        z_top = float(np.median(Z[top]))
        xy = np.stack([X[top], Y[top]], axis=1).astype(np.float32)
        (cx_, cy_), (w_, h_), ang = cv2.minAreaRect(xy)
        long_s, short_s = max(w_, h_), min(w_, h_)
        if long_s > max_size or short_s < min_size:
            continue                      # tray, robot arm, noise ...

        # footprint: a rectangle fills its minAreaRect (~1.0), a circle fills ~0.785
        area = cv2.contourArea(cv2.convexHull(xy))
        extent = area / max(w_ * h_, 1e-9)
        if extent > 0.90:
            shape = "box"
            # angle of the long side
            yaw = np.deg2rad(ang if w_ >= h_ else ang + 90.0)
            lim = np.pi / 4 if long_s / short_s < 1.15 else np.pi / 2   # square: ambiguous mod 90 deg
            yaw = (yaw + lim) % (2 * lim) - lim
            size = (float(long_s), float(short_s))
            ctr = (float(cx_), float(cy_))
        else:
            shape = "cylinder"
            yaw = 0.0
            # centroid + equivalent-area radius: more robust than a rectangle for round shapes
            r = float(np.sqrt(area / np.pi))
            ctr = (float(xy[:, 0].mean()), float(xy[:, 1].mean()))
            size = (2 * r, 2 * r)

        hh = hsv[top]
        # circular mean of the hue (red wraps around 0/180)
        ang_h = hh[:, 0].astype(np.float64) * 2 * np.pi / 180.0
        h_mean = (np.arctan2(np.sin(ang_h).mean(), np.cos(ang_h).mean()) % (2 * np.pi)) * 180.0 / (2 * np.pi)
        color = hue_to_color(h_mean, float(np.median(hh[:, 1])))

        vs, us = np.nonzero(sel)
        out.append(Detection(color, shape, ctr[0], ctr[1], z_top, size, float(yaw),
                             int(sel.sum()), (int(us.mean()), int(vs.mean()))))
    out.sort(key=lambda d: (d.y, d.x))
    return out


def draw_debug(rgb: np.ndarray, dets: List[Detection]) -> np.ndarray:
    """RGB image with a label next to every detection (returns RGB)."""
    img = np.ascontiguousarray(rgb.copy())
    for d in dets:
        u, v = d.px
        cv2.circle(img, (u, v), 4, (255, 255, 255), -1)
        cv2.putText(img, f"{d.name} ({d.x:.2f},{d.y:.2f})", (u + 6, v - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img
