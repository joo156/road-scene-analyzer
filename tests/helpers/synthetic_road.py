"""Synthetic dash-cam clips with exact ground truth for the video features (ego-speed, FCW, trip report).

A road texture lives on the ground plane, drawn in an EXTENDED top view of the calibrated TuSimple camera
(TOP rows -extend_px .. 719, so the road continues beyond the calibrated band towards the horizon). The car
drives forward at speed_mps: frame k shows the texture moved down by k * speed / fps / sy TOP px (TOP v grows
toward the camera), warped into the 1280x720 image with the plane homography (TOP -> IMAGE). Lane lines sit at
the calibrated ego-lane x (lane.fit.expected_x). An optional lead vehicle (a box drawn upright, not on the
plane) stands in the ego lane at forward distance Z(t) = z0 - closing_mps * t; its image height is
f * height_m / depth, so its true time-to-collision is Z(t) / closing_mps.

No real driving footage is used; everything is rendered here.
"""
from __future__ import annotations

import cv2
import numpy as np


def _plane_camera(cfg):
    from rsa import distance
    return distance.build_camera(cfg)


def ground_texture(h, w, rng, sigma=2.5, lanes_x=(142.2, 497.8), sy=0.014812, dash=True):
    """Grey asphalt noise (blurred, so it is trackable and not aliased) with the ego-lane lines at lanes_x (left
    solid, right dashed 3.05 m every 6.1 m), one more lane on each side (dashed line, then a solid edge line) and
    grass beyond the shoulders. uint8 (h, w); lanes_x in texture columns."""
    t = rng.normal(0, 1, (h, w)).astype(np.float32)
    t = cv2.GaussianBlur(t, (0, 0), sigma)
    t = (t - t.mean()) / (t.std() + 1e-9)
    tex = np.clip(95 + 14 * t, 0, 255)          # darker, low-contrast asphalt: only the paint passes the white mask
    xl, xr = lanes_x
    lw = xr - xl
    tex[:, : max(int(xl - 1.3 * lw), 0)] *= 0.5             # grass beyond the shoulders, darker
    tex[:, min(int(xr + 1.3 * lw), w):] *= 0.5
    half = 7
    period, length = 6.1 / sy, 3.05 / sy          # short gaps: the 10.7 m calibrated band always shows a dash
    on = (np.arange(h) % period) < length

    def line(x, dashed):
        cols = np.arange(max(int(x) - half, 0), min(int(x) + half, w))
        if len(cols):
            tex[np.ix_(on if dashed else np.ones(h, bool), cols)] = 235
    line(xl, False)
    line(xr, dash)
    line(xl - lw, True)                            # neighbour lanes (outside the calibrated top view)
    line(xr + lw, True)
    line(xl - 1.2 * lw, False)                     # road edges
    line(xr + 1.2 * lw, False)
    return tex.astype(np.uint8)


def render_clip(cfg, n_frames=40, fps=20.0, speed_mps=20.0, extend_px=1500, seed=0, lead=None, sprite=None,
                sky=(200, 170, 140), supersample=2):
    """List of BGR 1280x720 frames + ground truth.

    lead: None or dict(z0=40.0, closing_mps=9.0, height_m=1.5, width_m=1.8, lateral_m=0.0) for a lead vehicle
    in the ego lane. sprite: optional BGR image of a vehicle rear, resized into the lead box (else a dark box
    with tail lights). Returns (frames, gt) with gt = {'speed_mps', 'boxes' [(x, y, w, h) or None per frame],
    'ttc_s' [true TTC per frame (s) or nan], 'z_m' [forward distance per frame]}; frame k (1-based) is at
    time t = k / fps."""
    from rsa import lanes
    camera = _plane_camera(cfg)
    cam = lanes.load_camera(cfg['camera'])
    tw, th = (int(v) for v in cam['topview_wh'])
    sy = float(camera['sy'])
    rng = np.random.default_rng(seed)
    shift = speed_mps / fps / sy
    exp = cfg['lane']['fit'].get('expected_x') or [142.2, 497.8]
    H = int(th + extend_px + 40 + shift * (n_frames + 2) + 8)
    xpad = tw                                     # the road continues one top-view width on each side
    tex = ground_texture(H, tw + 2 * xpad, rng, lanes_x=(exp[0] + xpad, exp[1] + xpad), sy=sy)
    _, H_inv = lanes.road_homography(cam)
    T_ext = np.eye(3)
    T_ext[0, 2] = -float(xpad)
    T_ext[1, 2] = -float(extend_px)               # extended TOP (row 0 = TOP v -extend_px, col 0 = u -xpad) -> TOP
    G = H_inv @ T_ext                             # extended TOP -> IMAGE
    frames, boxes, ttcs, zs = [], [], [], []
    below = 40                                    # texture rows below TOP 720 (the image bottom is TOP ~735)
    S = np.diag([float(supersample), float(supersample), 1.0])
    big_wh = (int(1280 * supersample), int(720 * supersample))
    plane_rows = th + extend_px + below
    for k in range(1, n_frames + 1):
        off = H - plane_rows - k * shift          # texture row shown at extended-TOP row 0
        T_off = np.eye(3)
        T_off[1, 2] = -off                        # texture -> extended TOP
        # Supersample then area-downsample: the far road is compressed many times, so a direct warp aliases.
        big = cv2.warpPerspective(tex, S @ G @ T_off, big_wh, flags=cv2.INTER_LINEAR, borderValue=0)
        g = cv2.resize(big, (1280, 720), interpolation=cv2.INTER_AREA) if supersample != 1 else big
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        if k == 1:
            band = np.zeros(tex.shape, np.uint8)
            band[int(np.ceil(off)):int(off) + plane_rows] = 255
            valid = cv2.warpPerspective(band, G @ T_off, (1280, 720), flags=cv2.INTER_NEAREST) > 0
        img[~valid] = sky
        box, ttc, z = None, np.nan, np.nan
        if lead is not None:
            t = k / fps
            z = float(lead['z0'] - lead['closing_mps'] * t)
            if z > 2.0:
                ttc = z / float(lead['closing_mps'])
                box = _lead_box(camera, z, lead)
                if box is not None:
                    _draw_vehicle(img, box, sprite)
        frames.append(img)
        boxes.append(box)
        ttcs.append(ttc)
        zs.append(z)
    return frames, {'speed_mps': speed_mps, 'boxes': boxes, 'ttc_s': ttcs, 'z_m': zs, 'fps': fps}


def _lead_box(camera, z, lead):
    """Image box (x, y, w, h) of an upright vehicle whose rear stands on the ground at forward distance z."""
    C = camera['C']
    lat = float(lead.get('lateral_m', 0.0))
    # Ground contact point of the rear centre (VEHICLE frame forward z, lateral lat) -> PLANE metres -> IMAGE.
    X, Y = lat + C[0], z + C[1]
    P = np.array([[X - lead['width_m'] / 2, Y, 0.0], [X + lead['width_m'] / 2, Y, 0.0],
                  [X - lead['width_m'] / 2, Y, lead['height_m']], [X + lead['width_m'] / 2, Y, lead['height_m']]])
    K, R, t = camera['K'], camera['R'], camera['t']
    cam_pts = (R @ P.T).T + t
    if (cam_pts[:, 2] <= 0.5).any():
        return None
    uv = (K @ cam_pts.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    x0, y0 = uv[:, 0].min(), uv[:, 1].min()
    x1, y1 = uv[:, 0].max(), uv[:, 1].max()
    if x1 < 0 or x0 > 1279 or y1 < 0 or y0 > 719:
        return None
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def _draw_vehicle(img, box, sprite=None):
    x, y, w, h = box
    x0, y0, x1, y1 = int(round(x)), int(round(y)), int(round(x + w)), int(round(y + h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    if sprite is not None:
        spr = cv2.resize(sprite, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
        if X1 > X0 and Y1 > Y0:
            img[Y0:Y1, X0:X1] = spr[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
        return
    cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 160), -1)
    lw = max((x1 - x0) // 6, 1)
    ly = y0 + (y1 - y0) // 3
    cv2.rectangle(img, (x0 + 2, ly), (x0 + 2 + lw, ly + max(lw // 2, 1)), (0, 0, 255), -1)
    cv2.rectangle(img, (x1 - 2 - lw, ly), (x1 - 2, ly + max(lw // 2, 1)), (0, 0, 255), -1)


def write_clip(frames, path, fps=20.0, fourcc='mp4v'):
    """Write BGR frames as a video file (for the GUI handler)."""
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
    for f in frames:
        wr.write(f)
    wr.release()
    return path
