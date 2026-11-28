"""Render the pick_place_world scene top-down with a numpy ray-caster (same camera model as the SDF)
and check that object_detection.detect_objects recovers the ground-truth poses."""
import sys, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'scripts'))
import object_detection as od

W, H, HFOV = 640, 480, 1.2
fx = (W / 2) / np.tan(HFOV / 2)
K = [fx, 0, W / 2, 0, fx, H / 2, 0, 0, 1]
CAM = np.array([0.45, 0.0, 0.70])
# optical axes in world (see launch file): x_o=(0,-1,0) y_o=(-1,0,0) z_o=(0,0,-1); quat (0.7071,-0.7071,0,0)
T = od.pose_to_T(*CAM, 0.70710678, -0.70710678, 0.0, 0.0)
print("R from quaternion:\n", T[:3, :3].round(3))

# ground truth (robot frame, z=0 on table): name, kind, x, y, yaw, dims, rgb
GT = [
    ("red_cube",    "box", 0.45, 0.20, 0.3,  (0.05, 0.05, 0.05), (0.9, 0.1, 0.1)),
    ("green_cube",  "box", 0.55, 0.05, 0.0,  (0.05, 0.05, 0.05), (0.1, 0.7, 0.1)),
    ("yellow_block","box", 0.40, -0.15, -0.4, (0.04, 0.04, 0.08), (0.95, 0.8, 0.1)),
    ("blue_can",    "cyl", 0.50, 0.30, 0.0,  (0.03, 0.09),        (0.1, 0.2, 0.9)),
    ("orange_cyl",  "cyl", 0.30, 0.25, 0.0,  (0.025, 0.06),       (1.0, 0.5, 0.0)),
]
cx_, cy_, w_, d_, t_, h_ = 0.45, -0.30, 0.22, 0.22, 0.015, 0.05
TRAY = [(cx_, cy_, 0, (w_, d_, 0.01)), (cx_, cy_ + d_/2 - t_/2, 0, (w_, t_, h_)), (cx_, cy_ - d_/2 + t_/2, 0, (w_, t_, h_)),
        (cx_ + w_/2 - t_/2, cy_, 0, (t_, d_, h_)), (cx_ - w_/2 + t_/2, cy_, 0, (t_, d_, h_))]
TRAYC = (0.2, 0.4, 0.8)

u, v = np.meshgrid(np.arange(W) + 0.5 - 0.5, np.arange(H))   # pixel centres at integer coords (cx=W/2)
dirs_cam = np.stack([(u - W/2) / fx, (v - H/2) / fx, np.ones_like(u, float)], -1)
D = dirs_cam @ T[:3, :3].T            # z_cam component = 1  ->  t is the z-depth
O = CAM
best_t = np.full((H, W), np.inf); col = np.zeros((H, W, 3))

def upd(t, c):
    global best_t, col
    m = (t > 0) & (t < best_t); best_t = np.where(m, t, best_t); col[m] = c

def box_hit(x, y, yaw, size, c, z0=0.0):
    sx, sy, sz = size
    cs, sn = np.cos(-yaw), np.sin(-yaw)
    o = np.array([O[0]-x, O[1]-y, O[2]-z0])
    o_l = np.array([cs*o[0]-sn*o[1], sn*o[0]+cs*o[1], o[2]])
    d_l = np.stack([cs*D[...,0]-sn*D[...,1], sn*D[...,0]+cs*D[...,1], D[...,2]], -1)
    lo = np.array([-sx/2, -sy/2, 0.0]); hi = np.array([sx/2, sy/2, sz])
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (lo - o_l) / d_l; t2 = (hi - o_l) / d_l
    tmin = np.minimum(t1, t2).max(-1); tmax = np.maximum(t1, t2).min(-1)
    ok = tmax >= np.maximum(tmin, 0)
    t = np.where(ok, tmin, np.inf)
    # shading: top face lit, sides darker
    zhit = o_l[2] + t * d_l[..., 2]
    shade = np.where(np.abs(zhit - sz) < 1e-6, 1.0, 0.7)
    cc = np.array(c)[None, None, :] * shade[..., None]
    m = (t > 0) & (t < best_t)
    best_t[m] = t[m]; col[m] = cc[m]

def cyl_hit(x, y, r, hgt, c):
    ox, oy = O[0]-x, O[1]-y
    a = D[...,0]**2 + D[...,1]**2; b = 2*(ox*D[...,0] + oy*D[...,1]); cc = ox*ox + oy*oy - r*r
    disc = b*b - 4*a*cc
    with np.errstate(invalid='ignore', divide='ignore'):
        ts = (-b - np.sqrt(disc)) / (2*a)
    zs = O[2] + ts * D[..., 2]
    side = np.where((disc >= 0) & (zs >= 0) & (zs <= hgt), ts, np.inf)
    tcap = (hgt - O[2]) / D[..., 2]
    xc = ox + tcap*D[...,0]; yc = oy + tcap*D[...,1]
    cap = np.where(xc*xc + yc*yc <= r*r, tcap, np.inf)
    for t, shade in ((side, 0.7), (cap, 1.0)):
        m = (t > 0) & (t < best_t)
        best_t[m] = t[m]; col[m] = np.array(c) * shade

# table plane (z=0, brownish) then objects
upd((0 - O[2]) / D[..., 2], (0.76, 0.6, 0.42))
for (x, y, yaw, size) in TRAY: box_hit(x, y, yaw, size, TRAYC)
for name, kind, x, y, yaw, dims, c in GT:
    if kind == "box": box_hit(x, y, yaw, dims, c)
    else: cyl_hit(x, y, dims[0], dims[1], c)

depth = best_t.astype(np.float32)
depth += np.random.default_rng(0).normal(0, 0.002, depth.shape).astype(np.float32)   # 2 mm sensor noise
rgb = (np.clip(col * 0.9 + np.random.default_rng(1).normal(0, 0.01, col.shape), 0, 1) * 255).astype(np.uint8)

dets = od.detect_objects(rgb, depth, K, T)
print(f"\n{len(dets)} detections")
for d in dets:
    print(f"{d.name:16s} x={d.x:+.3f} y={d.y:+.3f} z_top={d.z_top:.3f} size={d.size_xy[0]:.3f}x{d.size_xy[1]:.3f} yaw={np.rad2deg(d.yaw):+6.1f}deg")
print("\nerrors vs ground truth:")
for name, kind, x, y, yaw, dims, c in GT:
    col_ = name.split('_')[0]
    m = [d for d in dets if d.color == col_]
    if not m: print(name, "NOT FOUND"); continue
    d = m[0]; hgt = dims[2] if kind == "box" else dims[1]
    print(f"{name:14s} dxy = {1000*np.hypot(d.x-x, d.y-y):4.1f} mm   dz_top = {1000*(d.z_top-hgt):+4.1f} mm   shape={d.shape}")
import cv2
cv2.imwrite('synth_debug.png', cv2.cvtColor(od.draw_debug(rgb, dets), cv2.COLOR_RGB2BGR))
