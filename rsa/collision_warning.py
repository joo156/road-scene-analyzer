"""Forward collision warning (FCW): time-to-collision from the scale change of tracked vehicle boxes.

Why the box scale gives time-to-collision without metres (Lee 1976, "tau"): a vehicle of real size S at
forward distance Z images to s = f * S / Z px. With a constant closing speed v = -dZ/dt,
    1 / s = Z / (f * S) = (Z0 - v * t) / (f * S)
is LINEAR in t, and TTC = Z / v = -(1/s) / (d(1/s)/dt). Neither f, S nor Z is needed, so FCW works for an
uncalibrated camera too. We fit u = s_ref / s (s_ref = newest size, so u is near 1) by least squares
against time over the detector observations of the last fcw.window_s seconds and read TTC at the NEWEST
observation: TTC = -u_hat(t_last) / slope. The log-size slope d ln s / dt = 1 / TTC is the usual
textbook form; fitted over a window it gives the TTC at the window centre, half a window late, while the
1/s line is exact for a constant closing speed. The log growth rate (-slope / u_hat) is reported too.

Size s: sqrt(w * h) by default (fcw.size), less sensitive to a box that is clipped on one side than h.
Only DETECTOR observations are fitted (rsa.tracking rows['det_box']), never the Kalman predictions in
between: those follow the filter's own velocity and would confirm themselves.

Noise guards (all must hold before a TTC exists): at least fcw.min_obs observations spanning
fcw.min_span_s, box growth >= fcw.min_growth over the window, slope / standard error >= fcw.min_t_stat,
and a growing box (TTC is undefined for a constant or shrinking box). A track warns after fcw.confirm
consecutive fits below fcw.ttc_threshold_s, only while its box bottom-centre is in the ego path, and the
banner holds fcw.hold_frames frames after the last warning frame (no flicker).

Ego path: the box bottom-centre is mapped into the TOP frame with H_road (IMAGE -> TOP) and must lie
between the tracked ego-lane lines there (a TOP line extrapolates naturally beyond the calibrated band,
where far vehicles stand), widened by fcw.path_margin lane widths on each side. One lane: the other side
is that lane shifted by the calibrated lane width. No lane: the calibrated corridor lane.fit.expected_x
(the median TuSimple train ego lane in the TOP frame). Points above the horizon are never in the path.

State is plain dicts; frames are 1-based, time t = frame / fps (s). Failure is a value (NaN TTC).
NOT validated on real driving footage: there are no TTC labels in our data; tests are synthetic.
"""
from __future__ import annotations

import cv2
import numpy as np

DEFAULTS = {'enabled': True, 'ttc_threshold_s': 2.5, 'window_s': 1.0, 'min_obs': 4, 'min_span_s': 0.4,
            'min_growth': 0.05, 'min_t_stat': 3.0, 'confirm': 2, 'hold_frames': 5, 'size': 'sqrt_area',
            'path_margin': 0.15, 'min_box_h': 12, 'max_stale_s': 0.6, 'max_ttc_shown_s': 10.0, 'history': 40}
FCW_COLOR = (0, 0, 230)      # BGR: banner and warning TTC labels
TTC_COLOR = (0, 165, 255)    # BGR orange: in-path TTC label without a warning


def settings(cfg) -> dict | None:
    """The fcw block merged over DEFAULTS, or None when the config has no fcw block or enabled is false
    (experiment configs E1 to E12 have none, so their video runs are unchanged)."""
    fc = (cfg or {}).get('fcw')
    if fc is None or not fc.get('enabled', True):
        return None
    out = dict(DEFAULTS)
    out.update(fc)
    return out


def box_size(w, h, mode='sqrt_area'):
    """Robust box size (px): sqrt(w * h) | h | w."""
    w, h = np.asarray(w, float), np.asarray(h, float)
    if mode == 'height':
        return h
    if mode == 'width':
        return w
    if mode == 'sqrt_area':
        return np.sqrt(np.clip(w, 0, None) * np.clip(h, 0, None))
    raise ValueError(f"fcw.size must be 'sqrt_area', 'height' or 'width', got {mode!r}")


def fit_ttc(times, sizes, fc) -> dict:
    """TTC (s) at the newest observation from (time s, size px) pairs, with the noise guards of fc.

    Returns {'ttc_s' (nan unless every guard holds), 'rate' (log growth per s, d ln s / dt at the newest
    observation; nan if < 2 points), 'n', 'span_s', 'growth' (s_last / s_first - 1), 't_stat', 'ok'}."""
    t = np.asarray(times, float)
    s = np.asarray(sizes, float)
    keep = np.isfinite(t) & np.isfinite(s) & (s > 0)
    t, s = t[keep], s[keep]
    out = {'ttc_s': np.nan, 'rate': np.nan, 'n': int(len(t)), 'span_s': float(np.ptp(t)) if len(t) else 0.0,
           'growth': np.nan, 't_stat': np.nan, 'ok': False}
    if len(t) < 2 or out['span_s'] <= 0:
        return out
    u = s[-1] / s                               # u = s_ref / s, proportional to the forward distance
    tc = t - t[-1]                              # time relative to the newest observation
    A = np.c_[np.ones_like(tc), tc]
    coef, *_ = np.linalg.lstsq(A, u, rcond=None)
    a, b = float(coef[0]), float(coef[1])       # u_hat(t_last) = a, slope b (< 0 while closing in)
    out['growth'] = float(s[-1] / s[0] - 1.0)
    out['rate'] = float(-b / a) if a > 0 else np.nan
    if len(t) >= 3:
        resid = u - A @ coef
        sxx = float(np.sum((tc - tc.mean()) ** 2))
        se = np.sqrt(float(resid @ resid) / (len(t) - 2) / sxx) if sxx > 0 else np.inf
        out['t_stat'] = float(abs(b) / se) if se > 0 else np.inf
    ok = (len(t) >= int(fc['min_obs']) and out['span_s'] >= float(fc['min_span_s'])
          and out['growth'] >= float(fc['min_growth']) and b < 0 and a > 0
          and np.isfinite(out['t_stat']) and out['t_stat'] >= float(fc['min_t_stat']))
    if ok:
        out['ttc_s'] = float(-a / b)
        out['ok'] = True
    return out


# ---------------------------------------------------------------- ego path

def _lane_x(lane, v):
    from rsa import lanes
    return lanes.lane_x(lane, np.asarray(v, float))


def in_ego_path(points_xy, lanes_top, H_road, topview_wh, fc, expected_x=None, image_wh=(1280, 720)) -> np.ndarray:
    """(N,) bool: IMAGE points (box bottom-centres) inside the ego path (see the module docstring).

    lanes_top: {'left': coeffs | None, 'right': ...} in the TOP frame (lanes.track_lanes); H_road IMAGE -> TOP;
    expected_x: the calibrated [left, right] TOP x (lane.fit.expected_x) for the corridor and the lane width."""
    p = np.asarray(points_xy, np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros(0, bool)
    Hr = np.asarray(H_road, np.float64)
    q = np.c_[p, np.ones(len(p))] @ Hr.T
    w_img, h_img = float(image_wh[0]), float(image_wh[1])
    ref = float(Hr[2] @ [w_img / 2.0, h_img - 1.0, 1.0])       # sign of w for a road point (bottom centre)
    valid = q[:, 2] * np.sign(ref) > 1e-12                      # other sign: at or above the horizon
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
    tw = float(topview_wh[0])
    exp = list(expected_x) if expected_x else [0.25 * tw, 0.75 * tw]
    width = float(exp[1] - exp[0])
    left = (lanes_top or {}).get('left')
    right = (lanes_top or {}).get('right')
    if left is not None and right is not None:
        xl, xr = _lane_x(left, v), _lane_x(right, v)
    elif left is not None:
        xl = _lane_x(left, v)
        xr = xl + width
    elif right is not None:
        xr = _lane_x(right, v)
        xl = xr - width
    else:
        xl, xr = np.full(len(p), exp[0]), np.full(len(p), exp[1])
    lo, hi = np.minimum(xl, xr), np.maximum(xl, xr)
    m = float(fc.get('path_margin', 0.0)) * width
    with np.errstate(invalid='ignore'):
        return valid & np.isfinite(u) & (u >= lo - m) & (u <= hi + m)


# ---------------------------------------------------------------- per-frame state

def fcw_new() -> dict:
    """Empty FCW state: per-track observation history and confirmation counts, banner hold counter."""
    return {'hist': {}, 'fit': {}, 'below': {}, 'hold': 0, 'on': False}


def fcw_step(state, rows, frame, fps, path_mask, fc, vehicle_mask=None) -> tuple[dict, dict]:
    """Advance FCW by one frame.

    rows: this frame's rsa.tracking rows (with 'det_box' = the detector box when observed, else None);
    frame: 1-based frame index; fps: frames per second; path_mask (len(rows),) bool from in_ego_path;
    vehicle_mask (len(rows),) bool, False for background tracks (default all True).
    Returns (new state, info): info {'ttc': {track_id: TTC now (s) or nan}, 'in_path': {track_id: bool},
    'warn_ids': [track ids warning this frame], 'warning' (banner on, with hold), 'min_ttc_s' (smallest
    in-path TTC this frame, nan if none), 'min_ttc_track' (its id or None), 'new_fit': {track_id: fit dict}}.
    TTC between observations = the fitted TTC minus the time since that observation (constant closing
    speed); it expires after fc.max_stale_s without a new observation."""
    st = {'hist': dict(state['hist']), 'fit': dict(state['fit']), 'below': dict(state['below']),
          'hold': int(state['hold']), 'on': bool(state['on'])}
    t_now = frame / float(fps)
    thr = float(fc['ttc_threshold_s'])
    vehicle_mask = np.ones(len(rows), bool) if vehicle_mask is None else np.asarray(vehicle_mask, bool)
    alive = {r['track_id'] for r in rows}
    for k in [k for k in st['hist'] if k not in alive]:      # forget tracks the tracker dropped or hides
        st['hist'].pop(k, None), st['fit'].pop(k, None), st['below'].pop(k, None)
    info = {'ttc': {}, 'in_path': {}, 'warn_ids': [], 'warning': False, 'min_ttc_s': np.nan,
            'min_ttc_track': None, 'new_fit': {}}
    for r, in_path, is_veh in zip(rows, path_mask, vehicle_mask):
        tid = r['track_id']
        info['in_path'][tid] = bool(in_path and is_veh)
        det = r.get('det_box')
        if det is not None and is_veh:
            dw, dh = float(det[2]), float(det[3])
            if dh >= float(fc['min_box_h']):
                h = [o for o in st['hist'].get(tid, []) if t_now - o[0] <= float(fc['window_s']) + 1e-9]
                h.append((t_now, float(box_size(dw, dh, fc['size']))))
                st['hist'][tid] = h[-int(fc['history']):]
                f = fit_ttc([o[0] for o in st['hist'][tid]], [o[1] for o in st['hist'][tid]], fc)
                f['t'] = t_now
                st['fit'][tid] = f
                info['new_fit'][tid] = f
                st['below'][tid] = st['below'].get(tid, 0) + 1 if (f['ok'] and f['ttc_s'] < thr) else 0
        f = st['fit'].get(tid)
        ttc = np.nan
        if f is not None and f['ok'] and t_now - f['t'] <= float(fc['max_stale_s']) + 1e-9:
            ttc = max(f['ttc_s'] - (t_now - f['t']), 0.0)
        info['ttc'][tid] = ttc
        if info['in_path'][tid] and np.isfinite(ttc):
            if not np.isfinite(info['min_ttc_s']) or ttc < info['min_ttc_s']:
                info['min_ttc_s'], info['min_ttc_track'] = float(ttc), tid
            if ttc < thr and st['below'].get(tid, 0) >= int(fc['confirm']):
                info['warn_ids'].append(tid)
    if info['warn_ids']:
        st['hold'] = int(fc['hold_frames'])
        st['on'] = True
    elif st['hold'] > 0:
        st['hold'] -= 1
        st['on'] = st['hold'] > 0
    else:
        st['on'] = False
    info['warning'] = st['on']
    return st, info


def episodes(flags, fps=None) -> list[dict]:
    """Runs of consecutive True flags (frame order, 1-based frames): [{'start_frame', 'end_frame', 'n_frames'}
    (+ 'start_s', 'end_s' when fps is given)]."""
    f = np.asarray(flags, bool)
    out, start = [], None
    for i, v in enumerate(f, start=1):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(f)))
    eps = [{'start_frame': a, 'end_frame': b, 'n_frames': b - a + 1} for a, b in out]
    if fps:
        for e in eps:
            e['start_s'], e['end_s'] = e['start_frame'] / float(fps), e['end_frame'] / float(fps)
    return eps


# ---------------------------------------------------------------- drawing

def ttc_text(ttc) -> str:
    return f'TTC {ttc:.1f} s'


def draw(frame, rows, info, fc, banner_y=50):
    """Per-track TTC labels under the right end of the in-path boxes (red when the track warns, orange otherwise; only TTC
    below fc.max_ttc_shown_s) and the red COLLISION WARNING banner at banner_y. Draws in place; returns frame."""
    warn = set(info.get('warn_ids', []))
    for r in rows:
        tid = r['track_id']
        ttc = info['ttc'].get(tid, np.nan)
        if not info['in_path'].get(tid) or not np.isfinite(ttc) or ttc > float(fc['max_ttc_shown_s']):
            continue
        color = FCW_COLOR if tid in warn else TTC_COLOR
        text = ttc_text(ttc)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        # Under the box's RIGHT end: the GUI distance label sits under its left end (app.draw_distance_label).
        x = int(max(min(r['x'] + r['width'], frame.shape[1]) - tw - 8, 0))
        y = int(min(r['y'] + r['height'] + 4, frame.shape[0] - th - 8))
        cv2.rectangle(frame, (x, y), (x + tw + 8, y + th + 8), color, -1)
        cv2.putText(frame, text, (x + 4, y + th + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    if info.get('warning'):
        text = 'COLLISION WARNING'
        m = info.get('min_ttc_s')
        if m is not None and np.isfinite(m):
            text += f'  TTC {m:.1f} s'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)
        x0 = (frame.shape[1] - tw) // 2
        cv2.rectangle(frame, (x0 - 16, banner_y), (x0 + tw + 16, banner_y + th + 24), FCW_COLOR, -1)
        cv2.rectangle(frame, (x0 - 16, banner_y), (x0 + tw + 16, banner_y + th + 24), (255, 255, 255), 2)
        cv2.putText(frame, text, (x0, banner_y + th + 11), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3,
                    cv2.LINE_AA)
    return frame
