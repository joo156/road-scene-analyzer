"""Ego-speed: the car's own speed from the frame-to-frame motion of the road plane.

Method (per frame pair, then smoothed):
  1. Shi-Tomasi corners on the previous frame inside the calibrated road band (the camera trapezoid,
     lanes.roi_mask: where H_road was fitted) and outside the vehicle boxes grown by egospeed.box_pad_px
     (vehicles move on their own; the same reason as rsa.optical_flow.ego_select).
  2. Pyramidal Lucas-Kanade with the forward-backward check (rsa.optical_flow.lk_step) after a PRE-WARP: on a flat
     road, forward motion is a pure translation of the bird's-eye view, so phase correlation
     (cv2.phaseCorrelate) of the two top views (vehicle boxes blanked, half resolution) gives a coarse ground
     shift d0, and the second frame is warped back by the road-plane homography of d0
     (H_shift = H_road^-1 T(d0) H_road, IMAGE -> IMAGE). LK then only measures the small residual, without
     the scale change of the near field. Without it, the near field (60 to 90 px per frame at highway speed,
     stretched by up to 20 %) is beyond LK: on the synthetic road 72 km/h read as 16 km/h and 108 km/h failed.
     A weak correlation peak (< egospeed.min_response) falls back to the previous speed as d0.
     The pre-warp only starts LK; the speed comes from the tracked points (step 4).
  3. Both ends of every kept vector are mapped onto the metric ground plane of the CALIBRATED TuSimple
     camera (rsa.distance.ground_points: H_road IMAGE -> TOP, then sx, sy metres per TOP px measured in E8).
     A static road point comes closer by the distance the car drove: d = forward_0 - forward_1 (m).
  4. Robust per-frame displacement: the median of d after dropping vectors more than egospeed.mad_k MADs
     from the median; speed = median * fps (m/s). Frames with fewer than egospeed.min_points vectors, or an
     implausible value (> egospeed.max_kmh), give NaN, not a guess.
  5. Shown speed: the median of the per-frame values over the last egospeed.smooth_s seconds (needs at least
     a third of that window valid; half of the frames so far at the start of a clip).

Metres only for the calibrated camera: the caller passes the distance camera (rsa.distance.build_camera)
only when app.camera_is_calibrated and the horizon check pass (the rule the GUI already uses for distance);
otherwise camera is None and every value is NaN ("speed n/a (uncalibrated camera)").
ASSUMPTIONS: flat road, camera height and pitch as calibrated (a pitching car changes the plane mapping),
the road texture is static. Not validated on real driving footage (no speed ground truth in our data).
"""
from __future__ import annotations

import re

import cv2
import numpy as np

from rsa import distance, optical_flow

DEFAULTS = {'enabled': True, 'box_pad_px': 8, 'features': {'max_corners': 200, 'quality_level': 0.01,
            'min_distance': 10, 'block_size': 7},
            'lk': {'win_size': 21, 'max_level': 2, 'max_iter': 20, 'eps': 0.03, 'min_eig_threshold': 0.0001},
            'fb_thresh_px': 1.0, 'border_px': 4, 'min_points': 12, 'mad_k': 3.0, 'smooth_s': 1.0,
            'max_kmh': 250.0, 'init': 'phase', 'min_response': 0.05, 'limit_hold_s': 10.0, 'limit_margin_kmh': 3.0}
MPS_TO_KMH = 3.6


def settings(cfg) -> dict | None:
    """The egospeed block merged over DEFAULTS (nested features / lk too), or None when there is no block or
    enabled is false (experiment configs have none, so their video runs are unchanged)."""
    ec = (cfg or {}).get('egospeed')
    if ec is None or not ec.get('enabled', True):
        return None
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in ec.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def road_mask(shape_hw, cam, boxes=None, pad=0.0) -> np.ndarray:
    """uint8 0/255 mask: the camera trapezoid (calibrated road band) minus vehicle boxes grown by pad px."""
    from rsa import lanes
    m = lanes.roi_mask(shape_hw, cam)
    h, w = shape_hw[:2]
    for b in np.asarray(boxes if boxes is not None else [], float).reshape(-1, 4):
        x0, y0 = int(max(b[0] - pad, 0)), int(max(b[1] - pad, 0))
        x1, y1 = int(min(b[0] + b[2] + pad, w - 1)), int(min(b[1] + b[3] + pad, h - 1))
        if x1 > x0 and y1 > y0:
            m[y0:y1 + 1, x0:x1 + 1] = 0
    return m


def shift_homography(camera, d_m) -> np.ndarray:
    """IMAGE -> IMAGE homography of the road plane after the car drove d_m metres forward: a road point comes
    closer by d_m, i.e. its TOP row v grows by d_m / sy. H_shift = H_road^-1 @ T @ H_road (3x3 float64)."""
    T = np.eye(3)
    T[1, 2] = float(d_m) / float(camera['sy'])
    Hr = np.asarray(camera['H_road'], np.float64)
    return np.linalg.inv(Hr) @ T @ Hr


def topview_shift(g0, g1, camera, topview_wh, boxes=None, scale=0.5) -> tuple[float, float]:
    """Coarse forward ground shift (m) between two gray frames: phase correlation of their top views.

    Forward motion over a flat road moves the top view down (TOP v grows toward the camera) by
    d / sy TOP px everywhere. Vehicle boxes are filled with the frame's median grey first (they are not on the
    plane); the top views are rendered at `scale` (speed). Returns (shift_m, peak response 0..1)."""
    tw, th = int(round(topview_wh[0] * scale)), int(round(topview_wh[1] * scale))
    S = np.diag([scale, scale, 1.0]) @ np.asarray(camera['H_road'], np.float64)
    tops = []
    for g in (g0, g1):
        img = g
        if boxes is not None and len(boxes):
            img = g.copy()
            fill = int(np.median(g))
            for b in np.asarray(boxes, float).reshape(-1, 4):
                x0, y0 = int(max(b[0], 0)), int(max(b[1], 0))
                img[y0:int(b[1] + b[3]) + 1, x0:int(b[0] + b[2]) + 1] = fill
        tops.append(cv2.warpPerspective(img, S, (tw, th), flags=cv2.INTER_AREA).astype(np.float32))
    win = cv2.createHanningWindow((tw, th), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(tops[0], tops[1], win)
    return float(dy) / scale * float(camera['sy']), float(resp)


def pair_displacement(g0, g1, mask, camera, es, prior_m=None) -> dict:
    """Forward ground displacement (m) of the road between two gray frames.

    mask: road_mask for g0; camera: rsa.distance.build_camera dict; prior_m: coarse displacement for the
    pre-warp (topview_shift, or previous speed / fps), None or nan = no pre-warp.
    Returns {'d_m' (robust median, nan if too few vectors), 'n' (vectors used), 'n_tracked', 'p0', 'p1', 'used'}."""
    fcfg = {'flow': {'lk': es['lk'], 'fb_thresh_px': es['fb_thresh_px'], 'border_px': es['border_px']}}
    x, y, w, h = cv2.boundingRect(mask)        # corners only inside the road band: detect on its bounding box
    p0 = (optical_flow.detect_corners(g0[y:y + h, x:x + w], es['features'], mask[y:y + h, x:x + w]) + np.float32([x, y])
          if w > 0 and h > 0 else np.zeros((0, 2), np.float32))
    out = {'d_m': np.nan, 'n': 0, 'n_tracked': 0, 'p0': p0, 'p1': np.zeros_like(p0), 'used': np.zeros(len(p0), bool)}
    if len(p0) < int(es['min_points']):
        return out
    Hs = None
    if prior_m is not None and np.isfinite(prior_m) and abs(prior_m) > 1e-3:
        Hs = shift_homography(camera, prior_m)
        g1 = cv2.warpPerspective(g1, Hs, (g1.shape[1], g1.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    r = optical_flow.lk_step(g0, g1, p0, fcfg)
    p1 = r['p1'] if Hs is None else optical_flow.apply_h(Hs, r['p1']).astype(np.float32)
    gp0 = distance.ground_points(p0, camera)
    gp1 = distance.ground_points(p1, camera)
    d = gp0['forward_m'] - gp1['forward_m']
    ok = r['status'] & gp0['valid'] & gp1['valid'] & np.isfinite(d)
    out['p1'], out['n_tracked'] = p1, int(ok.sum())
    if ok.sum() < int(es['min_points']):
        return out
    med = float(np.median(d[ok]))
    mad = float(np.median(np.abs(d[ok] - med))) * 1.4826
    use = ok & (np.abs(d - med) <= max(float(es['mad_k']) * mad, 1e-3))
    if use.sum() < int(es['min_points']):
        return out
    out.update(d_m=float(np.median(d[use])), n=int(use.sum()), used=use)
    return out


def speed_new() -> dict:
    """Empty ego-speed state."""
    return {'g': None, 'mask': None, 'boxes': None, 'raw': [], 'last_mps': np.nan}


def speed_step(state, img_bgr, cam, boxes, camera, es, fps) -> tuple[dict, dict]:
    """Advance by one frame. img_bgr: clean 1280x720 frame (None = unreadable: the chain restarts);
    cam: lane camera dict (trapezoid for the road mask); boxes (M, 4) vehicle boxes of this frame;
    camera: metric distance camera, or None for an uncalibrated camera (all NaN, nothing computed).
    Returns (state, {'raw_mps', 'speed_mps' (smoothed), 'speed_kmh', 'raw_kmh', 'n_points', 'prior_m'})."""
    nan = {'raw_mps': np.nan, 'speed_mps': np.nan, 'speed_kmh': np.nan, 'raw_kmh': np.nan, 'n_points': 0,
           'prior_m': np.nan}
    if camera is None or es is None:
        return state, nan
    win = max(1, int(round(float(es['smooth_s']) * float(fps))))
    if img_bgr is None:
        st = {'g': None, 'mask': None, 'boxes': None, 'raw': (state['raw'] + [np.nan])[-win:],
              'last_mps': state['last_mps']}
        return st, nan
    g = optical_flow.to_gray(img_bgr)
    boxes = np.asarray(boxes if boxes is not None else [], float).reshape(-1, 4)
    mask = road_mask(g.shape, cam, boxes, float(es['box_pad_px']))
    raw, n, prior = np.nan, 0, np.nan
    if state['g'] is not None:
        prev = state['last_mps'] / float(fps) if np.isfinite(state['last_mps']) else None
        prior = prev
        if es.get('init', 'phase') == 'phase':
            both = np.vstack([state['boxes'], boxes]) if state['boxes'] is not None else boxes
            sh, resp = topview_shift(state['g'], g, camera, cam['topview_wh'], both)
            if resp >= float(es['min_response']):
                prior = sh
        elif es.get('init') in (None, 'none'):
            prior = None
        r = pair_displacement(state['g'], g, state['mask'], camera, es, prior)
        n = r['n']
        if np.isfinite(r['d_m']):
            raw = r['d_m'] * float(fps)
            if abs(raw) * MPS_TO_KMH > float(es['max_kmh']):
                raw = np.nan
    hist = (state['raw'] + [raw])[-win:]
    vals = np.asarray(hist, float)
    good = vals[np.isfinite(vals)]
    need = max(1, min(win // 3, len(hist) // 2))   # a third of the window (half of it at the clip start)
    smooth = float(np.median(good)) if len(good) >= need else np.nan
    st = {'g': g, 'mask': mask, 'boxes': boxes, 'raw': hist,
          'last_mps': smooth if np.isfinite(smooth) else (raw if np.isfinite(raw) else state['last_mps'])}
    return st, {'raw_mps': raw, 'speed_mps': smooth, 'speed_kmh': smooth * MPS_TO_KMH if np.isfinite(smooth) else np.nan,
                'raw_kmh': raw * MPS_TO_KMH if np.isfinite(raw) else np.nan, 'n_points': n,
                'prior_m': np.nan if prior is None else float(prior)}


MPH_TO_KMH = 1.609344


def limit_from_ref(ref_id) -> float | None:
    """Speed limit (km/h) of a matched reference sign id: 'speed_limit_25' is the US MUTCD R2-1 sign, so 25 mph."""
    m = re.fullmatch(r'speed_limit_(\d+)', str(ref_id or ''))
    return float(m.group(1)) * MPH_TO_KMH if m else None


def over_limit(speed_kmh, limit_kmh, margin_kmh=3.0) -> bool:
    """True when the (finite) ego speed exceeds the limit by more than margin_kmh."""
    return (speed_kmh is not None and limit_kmh is not None and np.isfinite(speed_kmh)
            and float(speed_kmh) > float(limit_kmh) + float(margin_kmh))


def speed_text(kmh, calibrated=True) -> str:
    """HUD / status text: '72 km/h', 'speed n/a (uncalibrated camera)', or 'speed --' while unknown."""
    if not calibrated:
        return 'speed n/a (uncalibrated camera)'
    return f'{kmh:.0f} km/h' if kmh is not None and np.isfinite(kmh) else 'speed --'
