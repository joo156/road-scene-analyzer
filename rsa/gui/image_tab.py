"""Image tab: drop any road photo and get lanes, classified vehicle boxes, sign matches and the bird's-eye view
with zero clicks.

All CV work is done by the existing modules (rsa.pipeline.run, rsa.lanes, rsa.models, rsa.sign_matching,
rsa.box_proposals); this file only handles input normalization, the camera trapezoid UI, box sources and display.
Results are rendered with rsa.pipeline.export / render_overlay, the same code that main.py predict uses, so the GUI
and the CLI cannot draw different results for the same input.

Box sources (radio "Boxes"):
  * Auto (detector): a pretrained COCO detector PROPOSES vehicle regions (optional step, see
    rsa/box_proposals.py); OUR object CNN gives the class that is shown and exported.
  * Auto (sliding window): multi-scale windows below the horizon scored by our CNN only.
  * Manual (click): two clicks on the preview per box, or edit the table.

Frames: every coordinate shown or typed in the GUI (boxes, camera points) is in the NORMALIZED
1280x720 frame (the photo after resize + center crop or pad to 16:9), see rsa/gui/helpers.py.

Phase 3 (rsa/distance.py, rsa/gradcam.py):
  * Distances: metres only with the calibrated TuSimple camera (unchanged trapezoid AND a photo that
    was already 1280x720); otherwise the table says n/a (uncalibrated camera).
  * Grad-CAM: pick a row of the box table (or the Explain dropdown) to see which crop pixels drove
    OUR CNN's class; same weights, logit bias and temperature as the table.

The small display helpers here (badge, to_rgb, placeholder, boxes_list / boxes_frame) and the distance and horizon
rules are shared with the Video and Thermal tabs.
"""
from __future__ import annotations

import copy
import html
import logging
import os
import time

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from rsa import lanes as lanes_mod
from rsa import pipeline
from rsa.gui import components as ui_c
from rsa.gui import helpers as gh
from rsa.gui import kpi as ui_kpi
from rsa.gui import model_cache
from rsa.gui.settings import (
    BOX_HEADERS, CUSTOM_CAMERA, DEFAULT_CONFIG, DEFAULT_PARAMS, ROOT, SAMPLE_BOXES, TOPVIEW_WH, _abs, distance_cfg,
)

log = logging.getLogger('rsa.app')


DISPLAY_WH = (960, 540)  # preview size sent to the browser; clicks are mapped back to 1280x720
TABLE_COLS = ['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score', 'predicted_class', 'score', 'distance',
              'status']
GAP_COL = 'gap_to_vehicle_ahead'   # added after 'distance' only when the "Gap to car ahead" box is ticked
NO_CALIB = 'n/a (uncalibrated camera)'
CALIB_TOL_PX = 0.5   # slider values are rounded to 0.1 px; anything farther from the yaml is a changed camera
BOX_MODES = [('Auto (detector)', 'detector'), ('Auto (sliding window)', 'sliding'), ('Manual (click)', 'manual')]
BG_COLOR = (150, 150, 150)  # dim gray for boxes our CNN rejected as background
# Lane plausibility, GUI only and only with an uncalibrated camera (horizon_mismatch): a fitted side whose inlier
# ratio (rsa.lanes.fit_side: inliers / candidate px within +-window of the line) is below this is reported as weakly
# supported. Measured on the 6 sign_scenes road photos with the GUI's camera choice, CNN filter off and on: the 5
# visually wrong 'ok' fits (neg_01, neg_02 both modes; sl_04 with the CNN) had 0.31 to 0.42 on their weaker side, the
# 2 correct ones (neg_03, auto camera) 0.62 to 0.74; synthetic test roads 0.67 to 1.00. Only 2 correct real cases, so
# this is a hint, not a test. A TuSimple demo frame (calibrated camera, runs/demo) has a side at 0.46, so the check is
# never applied when the horizon matches.
MIN_SUPPORT_RATIO = 0.5


def camera_is_calibrated(src_wh, params, cam_label) -> bool:
    """Metres are only meaningful with the camera they were calibrated for (runs/E8): the TuSimple
    trapezoid unchanged (sliders within CALIB_TOL_PX of camera_tusimple.yaml, no auto camera) AND an
    image that was already the 1280x720 pipeline size (no resize, crop or pad changed the pixels)."""
    if src_wh is None or tuple(int(v) for v in src_wh) != gh.PIPELINE_WH or cam_label != 'slider':
        return False
    p = gh.sanitize_params(params)
    return all(abs(p[k] - DEFAULT_PARAMS[k]) <= CALIB_TOL_PX for k in gh.PARAM_KEYS)


HORIZON_TOL_PX = 30.0  # TuSimple frames: auto VP row within about 20 px of the camera's; BDD100K frames 33 to 290 px off


def horizon_mismatch(imgs) -> tuple[bool, float | None]:
    """A 1280x720 frame from ANOTHER camera passes the size test, so the horizon is checked too: the median
    auto vanishing-point row (Canny + Hough, rsa.gui.helpers) over imgs must be within HORIZON_TOL_PX of the
    TuSimple camera's. Measured on 24 TuSimple test frames (0 flagged) and 11 BDD100K frames with a VP
    (11 flagged). No VP found: (True, None), the camera cannot be confirmed, so no metres (1 of 25 TuSimple
    frames had no VP; video mode tries 3 probe frames). The VP comes from image_vp (cached per image)."""
    ys = [v[1] for v in (model_cache.image_vp(im) for im in imgs) if v is not None]
    if not ys:
        return True, None
    vy = float(np.median(ys))
    return abs(vy - DEFAULT_PARAMS['vp_y']) > HORIZON_TOL_PX, vy


def horizon_note(vy) -> str:
    if vy is None:
        return 'no vanishing point was found, so the camera cannot be confirmed as the TuSimple one'
    return (f"the horizon (vanishing point row {vy:.0f}) is not the TuSimple camera's "
            f"({DEFAULT_PARAMS['vp_y']:.0f}), so this is another camera")


def box_distances(boxes_df, labels, cfg, image_wh):
    """distance.estimate_distances for vehicle boxes (x, y, width, height columns) with the TuSimple camera."""
    from rsa import distance
    if boxes_df is None or len(boxes_df) == 0:
        return []
    return distance.estimate_distances(boxes_df, list(labels), distance_cfg(cfg), model_cache.distance_camera(cfg),
                                       image_wh=image_wh)


MAX_SHOWN_M = 150.0  # beyond this a few px of box error moves the estimate by tens of metres: show '>150 m'


def dist_label(d) -> str:
    """distance.distance_label, capped at MAX_SHOWN_M (far boxes near the horizon are not meaningful in metres)."""
    from rsa import distance
    if np.isfinite(d.get('distance_m', np.nan)) and d['distance_m'] > MAX_SHOWN_M:
        return f'>{MAX_SHOWN_M:.0f} m'
    return distance.distance_label(d)


def distance_text(d) -> str:
    """Table text for one estimate: '23 m (ground plane)', '~41 m* (size prior)' or 'n/a (flags)'."""
    lab = dist_label(d)
    if lab:
        return f"{lab} ({d['method'].replace('_', ' ')})"
    return 'n/a (' + (', '.join(f.replace('_', ' ') for f in d.get('flags', [])) or 'no estimate') + ')'


def gap_text(g) -> str:
    """Table text for one distance.lead_gaps dict."""
    from rsa import distance
    if np.isfinite(g.get('gap_m', np.nan)):
        return distance.gap_label(g)
    if g.get('lane') is None:
        return 'n/a (no ground-plane position within 80 m)'
    if g.get('overlap'):
        return 'n/a (overlaps the box ahead)'
    return 'none ahead in this lane'


def join_labels(*parts) -> str:
    return ', '.join(p for p in parts if p)


def draw_distance_label(img, box, text, color=(255, 255, 255)):
    """Small dark label just below a box (inside the image), e.g. '23 m'."""
    if not text:
        return img
    x, y, w, h = (int(round(float(v))) for v in box)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    H, W = img.shape[:2]
    lx = min(max(0, x), max(0, W - tw - 6))
    ly = y + h + 2 if y + h + th + base + 6 < H else max(0, y + h - th - base - 6)
    cv2.rectangle(img, (lx, ly), (lx + tw + 6, ly + th + base + 4), (20, 20, 20), -1)
    cv2.putText(img, text, (lx + 3, ly + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- small conversions

def params_from_values(vals) -> dict:
    return dict(zip(gh.PARAM_KEYS, (float(v) for v in vals)))


def boxes_list(df) -> list:
    """Editable table -> list of (x, y, w, h). Blank or non-numeric rows are ignored."""
    if df is None:
        return []
    d = pd.DataFrame(df).copy()
    if d.empty:
        return []
    d = d.iloc[:, :4]
    d.columns = BOX_HEADERS
    d = d.apply(pd.to_numeric, errors='coerce').dropna()
    return [tuple(float(v) for v in r) for r in d.itertuples(index=False)]


def boxes_frame(boxes) -> pd.DataFrame:
    """Always float columns: the Dataframe component is declared datatype='number'."""
    return pd.DataFrame([[round(float(v), 1) for v in b] for b in boxes], columns=BOX_HEADERS, dtype=float)


def to_rgb(img_bgr):
    return None if img_bgr is None else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preview(img, params, boxes, pending=None, cam=None):
    """Downscaled RGB preview with the trapezoid, VP, boxes and a pending first click.
    cam overrides the slider camera (used to show the auto-estimated camera Analyze picked)."""
    if img is None:
        return None
    p = gh.sanitize_params(params) if cam is None else gh.params_from_camera(cam)
    cam = gh.camera_from_params(p, gh.PIPELINE_WH, TOPVIEW_WH) if cam is None else cam
    drawn = gh.draw_trapezoid(img, cam, vp=(p['vp_x'], p['vp_y']), boxes=boxes, pending=pending)
    return to_rgb(cv2.resize(drawn, DISPLAY_WH, interpolation=cv2.INTER_AREA))


def badge(kind, text):
    """Status card (icon + text) for the Insights panel. kind: ok | warn | bad | info. The text is kept
    verbatim (a short "Topic:" lead-in is set in bold); colors come from rsa/gui/static/style.css."""
    return ui_c.badge_html(kind, text)


def geometry_note(params):
    p = gh.sanitize_params(params)
    return (f"Vanishing point ({p['vp_x']:.0f}, {p['vp_y']:.0f}); trapezoid rows {p['top_y']:.0f} to "
            f"{p['bottom_y']:.0f}; derived top width {gh.trapezoid_top_width(p):.0f} px. "
            'The sides always pass through the vanishing point, so straight lanes stay parallel in the top view.')


PLACEHOLDER_BG = (9, 13, 24)       # RGB, the GUI's dark media surface
PLACEHOLDER_FG = (176, 187, 205)   # muted text, about 9:1 on the background


def placeholder(text, wh=(640, 360)):
    """Dark RGB panel with a centered message and a short accent line, in the GUI's colors. Used instead
    of None so a stage panel never looks empty or broken when a stage legitimately has nothing to show."""
    out = np.empty((wh[1], wh[0], 3), np.uint8)
    out[:] = PLACEHOLDER_BG
    lines = text.split('\n')
    font, scale, lh = cv2.FONT_HERSHEY_DUPLEX, 0.62, 30
    top = wh[1] // 2 - (len(lines) * lh) // 2
    bar_w = min(96, wh[0] // 4)
    x0, y0 = (wh[0] - bar_w) // 2, max(4, top - 18)
    for k in range(bar_w):                      # cyan -> violet accent line above the message
        t = k / max(1, bar_w - 1)
        c = tuple(int(a + (b - a) * t) for a, b in zip((34, 211, 238), (192, 132, 252)))
        cv2.line(out, (x0 + k, y0), (x0 + k, y0 + 2), c, 1)
    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, font, scale, 1)
        cv2.putText(out, line, ((wh[0] - tw) // 2, top + i * lh + th + 4), font, scale, PLACEHOLDER_FG, 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------- event handlers

def rotate_bgr(img, deg):
    """Rotate by a multiple of 90 degrees, clockwise positive. Exact (np.rot90, no resampling), so
    a sideways phone photo becomes upright before it is fitted to 1280x720."""
    k = (int(deg) // 90) % 4
    return img if k == 0 else np.ascontiguousarray(np.rot90(img, -k))


def load_image_wh(path, mode, rot=0):
    """Read (EXIF-aware), rotate by rot degrees clockwise, normalize to 1280x720.
    Returns (image BGR or None, message, (w, h) of the photo after rotation, before normalization)."""
    if not path:
        return None, '', None
    img = rotate_bgr(gh.load_image_bgr(path), rot or 0)
    h, w = img.shape[:2]
    norm = gh.normalize_image(img, gh.PIPELINE_WH, mode=mode)
    msg = f'Loaded {w}x{h}' + ('' if (w, h) == gh.PIPELINE_WH else
                               f', {"center-cropped" if mode == "crop" else "padded"} to 1280x720')
    return norm, msg, (int(w), int(h))


def on_upload(path, mode, rot, *vals):
    """Outputs: normalized image, clicks, box table, preview, hint, original (w, h) (for distances)."""
    img, msg, wh = load_image_wh(path, mode, rot)
    if img is not None and rot:
        msg += f', rotated {int(rot)} deg clockwise'
    hint = badge('info', html.escape(msg) + '. Analyzing automatically...') if img is not None else ''
    return img, [], boxes_frame([]), preview(img, params_from_values(vals), []), hint, wh


def on_redraw(img, clicks, df, *vals):
    _, pending = gh.boxes_from_clicks(clicks or [])
    return preview(img, params_from_values(vals), boxes_list(df), pending), geometry_note(params_from_values(vals))


def on_click(img, clicks, df, vp_x, vp_y, top_y, bottom_y, bottom_cx, bottom_w, evt: gr.SelectData):
    """Two clicks = one box. evt.index is in preview pixels; map back to the 1280x720 frame.

    The slider values are named parameters on purpose. Gradio injects the SelectData argument by
    position (the index of the annotated parameter); after a *vals catch-all the parameter is
    keyword-only, Gradio never fills it and every click failed with "missing 1 required
    keyword-only argument: 'evt'" (the red Error badge on the preview and the box table).
    A finished box switches the Boxes radio to Manual, so Analyze uses the clicked boxes.
    """
    vals = (vp_x, vp_y, top_y, bottom_y, bottom_cx, bottom_w)
    if img is None or evt is None or evt.index is None:
        return clicks, df, gr.update(), gr.update()
    xy = gh.display_to_image_coords(evt.index[:2], DISPLAY_WH, gh.PIPELINE_WH)
    clicks = list(clicks or []) + [xy]
    boxes = boxes_list(df)
    new, pending = gh.boxes_from_clicks(clicks)
    mode = gr.update()
    if new:
        boxes += new
        clicks = []  # pair consumed; table now owns the box (it stays editable)
        mode = 'manual'
    return clicks, boxes_frame(boxes), preview(img, params_from_values(vals), boxes, pending), mode


def on_clear_boxes(img, *vals):
    return [], boxes_frame([]), preview(img, params_from_values(vals), [])


def on_auto(img, *vals):
    """Estimate the VP and move the trapezoid to it; keep the sliders on failure."""
    if img is None:
        return (*[gr.update()] * len(gh.PARAM_KEYS), badge('warn', 'Upload an image first.'))
    vp = gh.estimate_vanishing_point(img)
    if vp is None:
        return (*[gr.update()] * len(gh.PARAM_KEYS),
                badge('warn', 'Auto-estimate found no consistent pair of left and right lane lines; '
                      'the trapezoid was left unchanged. Align it by hand with the sliders.'))
    p = gh.params_for_new_vp(DEFAULT_PARAMS, vp)
    return (*[round(p[k], 1) for k in gh.PARAM_KEYS],
            badge('ok', f'Vanishing point estimated at ({vp[0]:.0f}, {vp[1]:.0f}). Check that the yellow '
                  'trapezoid sides follow the lane lines; fine-tune if needed.'))


def on_reset_camera():
    return tuple(round(DEFAULT_PARAMS[k], 1) for k in gh.PARAM_KEYS)


def on_save_camera(*vals):
    cam = gh.camera_from_params(params_from_values(vals), gh.PIPELINE_WH, TOPVIEW_WH)
    with open(CUSTOM_CAMERA, 'w') as f:
        f.write(gh.camera_yaml_text(cam, note=geometry_note(params_from_values(vals))))
    return badge('ok', f'Saved {os.path.relpath(CUSTOM_CAMERA, ROOT)}. Reuse it for this phone and mounting '
                 'via the camera key of a config.')


def stage_images(img, cam, cfg, score):
    """Candidate mask (image), top-view mask before / after the CNN patch filter, patch score map.
    One extra rsa.lanes.run_lanes call with the filter on (tens of ms plus one CNN batch).
    Never returns None for a panel: an empty stage gets a placeholder that says why."""
    c = copy.deepcopy(cfg)
    c['lane']['patch_filter'] = True
    res = lanes_mod.run_lanes(img, cam, c, score_patches=score)
    cand = img.copy()
    cand[res['mask'] > 0] = (0, 0, 255)

    def tint(top, m):
        out = top.copy()
        if m is not None:
            out[m > 0] = (0, 0, 255)
        return to_rgb(out)
    patch = res['info'].get('patch') or {}
    smap = patch.get('score_map')
    n_cand = int((res['top_mask'] > 0).sum())
    score_img = (to_rgb(gh.score_map_image(smap)) if smap is not None else
                 placeholder(f'No patch was scored\n({n_cand} candidate px in the top view)'))
    return (to_rgb(cand), tint(res['top_img'], res['top_mask']),
            tint(res['top_img'], res.get('top_mask_filtered')), score_img)


def choose_camera(img, slider_cam, cfg, score, use_cnn, timings):
    """Pick the camera for the lane path. Returns (cam, label, vp or None).

    The slider camera (TuSimple trapezoid by default) is tried first. When it does not give both
    lane boundaries, the Auto-estimate vanishing point camera is tried once (Canny + Hough
    consensus, rsa.gui.helpers.estimate_vanishing_point) and used only if IT gives both, so a
    wrong estimate never replaces a partial result silently. Both runs are lane-only (no boxes,
    no signs), so the extra cost is one lane pass.
    """
    return choose_camera_fr(img, slider_cam, cfg, score, use_cnn, timings)[:3]


def choose_camera_fr(img, slider_cam, cfg, score, use_cnn, timings):
    """choose_camera plus the lane-only FrameResult computed with the returned camera (the slider run when
    both fail). _analyze passes it to pipeline.run(lanes_from=...) instead of running the lane pass a second
    time with the same camera. Returns (cam, label, vp or None, FrameResult). The VP comes from image_vp."""
    t0 = time.perf_counter()
    sp = score if use_cnn else None
    first = pipeline.run(img, 'cam_check', None, slider_cam, cfg, score_patches=sp)
    timings['gui.camera_check'] = (time.perf_counter() - t0) * 1000
    if first.lane_status == 'ok':
        return slider_cam, 'slider', None, first
    t1 = time.perf_counter()
    vp = model_cache.image_vp(img)
    if vp is None:
        timings['gui.camera_auto_vp'] = (time.perf_counter() - t1) * 1000
        return slider_cam, 'slider_failed_no_vp', None, first
    p = gh.params_for_new_vp(DEFAULT_PARAMS, vp)
    auto_cam = gh.camera_from_params(p, gh.PIPELINE_WH, TOPVIEW_WH)
    second = pipeline.run(img, 'cam_check', None, auto_cam, cfg, score_patches=sp)
    timings['gui.camera_auto_vp'] = (time.perf_counter() - t1) * 1000
    if second.lane_status == 'ok':
        return auto_cam, 'auto', vp, second
    return slider_cam, 'both_failed', vp, first


def _draw_background_boxes(overlay, bg_rows):
    """Thin dim boxes for proposals our CNN rejected as background (visible, clearly not a vehicle)."""
    for r in bg_rows.itertuples():
        x, y, w, h = (int(round(float(v))) for v in (r.x, r.y, r.width, r.height))
        cv2.rectangle(overlay, (x, y), (x + w - 1, y + h - 1), BG_COLOR, 1, cv2.LINE_AA)
        cv2.putText(overlay, f'bg {float(r.score):.2f}', (x + 2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    BG_COLOR, 1, cv2.LINE_AA)
    return overlay


def analyze(img, df, use_lanes, use_objects, use_signs, use_cnn, show_stages,
            cfg_path, lane_w, obj_w, refs_dir, device,
            box_mode, hide_bg, det_thr, sw_thr, min_side, *vals):
    """Run rsa.pipeline.run on the normalized image and render with rsa.pipeline.export.

    Outputs (in order): overlay, top view, status HTML, box table, sign table, timings table,
    download files, 4 stage images, the editable box table, the preview, the camera used.
    The original photo size is unknown here, so distances show n/a; the GUI calls analyze_ui.
    """
    return _analyze(img, None, df, use_lanes, use_objects, use_signs, use_cnn, show_stages, cfg_path, lane_w, obj_w,
                    refs_dir, device, box_mode, hide_bg, det_thr, sw_thr, min_side, *vals)[:14]


def analyze_ui(img, src_wh, df, *rest, show_gaps=False):
    """analyze plus the phase 3 outputs: Explain dropdown, Grad-CAM image, Grad-CAM caption, explain state.
    src_wh: (w, h) of the photo before normalization (from on_upload), needed for the distance rule.
    show_gaps: add the gap to the vehicle ahead (labels, table column, status line)."""
    return _analyze(img, src_wh, df, *rest, show_gaps=show_gaps)


def analyze_ui_g(show_gaps, *args):
    """UI entry: the "Gap to car ahead" checkbox first, then the analyze_ui inputs."""
    return analyze_ui(*args, show_gaps=bool(show_gaps))


def _explain_outputs(img, ex, obj_w, idx=None):
    """(dropdown update, Grad-CAM image, caption) for the row idx of the explain state (None = default row)."""
    choices = [(c, i) for c, i in ex.get('choices', [])]
    if not choices:
        return (gr.update(choices=[], value=None),
                placeholder('No classified box to explain.\nRun Analyze with Objects on.'),
                'Grad-CAM shows which pixels of a box crop drove our CNN; it appears once a box is classified.')
    if idx is None:
        idx = ex.get('default', choices[0][1])
    image, cap = explain_row(img, ex, idx, obj_w)
    return gr.update(choices=choices, value=idx), image, cap


def explain_row(img, ex, idx, obj_w):
    """Grad-CAM of OUR object CNN for row idx: (RGB panel: letterboxed crop | overlay, Markdown caption).
    The class and probability come from gradcam.explain_box with the table's weights, 'auto' logit bias and
    temperature (rsa.models.make_crop_classifier settings), so they equal the table row."""
    from rsa import data, gradcam
    if img is None or idx is None or idx not in ex.get('rows', {}):
        return placeholder('Pick a box to explain.'), ''
    row = ex['rows'][idx]
    exp = model_cache.get_explainer(obj_w)
    if exp is None:
        return (placeholder('Object CNN weights not found:\nGrad-CAM needs the trained model.'),
                'Grad-CAM needs the trained object CNN weights.')
    model, bias, temp = exp
    crop_px, pad = int(ex.get('crop', 64)), float(ex.get('pad', 0.10))
    t0 = time.perf_counter()
    ov, info = gradcam.explain_box(model, img, row['box'], crop=crop_px, pad=pad, logit_bias=bias,
                                   temperature=temp, size=256, return_info=True)
    ms = (time.perf_counter() - t0) * 1000
    crop = data.letterbox_crop(img, *[float(v) for v in row['box']], size=crop_px, pad=pad)
    crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_NEAREST)
    panel = np.full((256 + 28, 256 * 2 + 8, 3), 255, np.uint8)
    panel[28:, :256] = crop
    panel[28:, 264:] = ov
    for x, t in ((4, 'input crop 64x64'), (268, 'Grad-CAM (red = evidence)')):
        cv2.putText(panel, t, (x, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
    cap = (f"**Box {idx + 1}: {info['class_name']}, p = {info['prob']:.3f}** (calibrated probability, the same "
           f"weights, logit bias and temperature as the box table; table says {row['label']} {row['score']:.3f}). "
           'How to read it: red and yellow areas are the crop pixels that pushed our CNN most toward this '
           'class, blue areas mattered little; a good map sits on the vehicle body, not on road or sky. '
           f'({ms:.0f} ms, layer {gradcam.DEFAULT_LAYER.get(type(model).__name__, "default")})')
    return to_rgb(panel), cap


def on_explain(img, ex, idx, obj_w):
    """Explain dropdown changed by the user."""
    if not ex or idx is None:
        return placeholder('Pick a box to explain.'), ''
    return explain_row(img, ex, int(idx), obj_w)


def on_box_select(img, ex, obj_w, evt: gr.SelectData):
    """A click on a row of the result box table explains that box (row index = table index)."""
    if not ex or evt is None or evt.index is None:
        return gr.update(), gr.update(), gr.update()
    r = int(evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index)
    if r not in ex.get('rows', {}):
        return gr.update(), placeholder(f'Row {r + 1} was not classified\n(no Grad-CAM).'), ''
    image, cap = explain_row(img, ex, r, obj_w)
    return gr.update(value=r), image, cap


def weak_sides(fr, min_ratio=MIN_SUPPORT_RATIO) -> list:
    """[(side, inlier ratio)] for fitted sides whose inlier ratio (rsa.lanes.fit_side: inliers / candidate points
    within +-window of the line, kept in fr.info['lane_info']['fit']) is below min_ratio: most candidate pixels
    near the line lie off it, the pattern of curbs, poles, walls and vegetation rather than lane paint.
    A GUI plausibility hint only (MIN_SUPPORT_RATIO explains the evidence); the fit itself is unchanged."""
    fit = (fr.info.get('lane_info') or {}).get('fit') or {}
    out = []
    for s in pipeline.SIDES:
        r = (fit.get(s) or {}).get('ratio')
        if fr.lanes.get(s) is not None and r is not None and float(r) < float(min_ratio):
            out.append((s, float(r)))
    return out


def uncalibrated_lane_text(fr, mode, cam_txt, horizon_y) -> str:
    """Lane status text for an 'ok' fit made with a camera that is not the calibrated TuSimple one
    (horizon_mismatch): names the camera, says why it is uncalibrated, asks for a visual check, and adds the
    weak-support sides (weak_sides) when there are any."""
    txt = (f'Lanes: both boundaries fitted, but with an uncalibrated camera ({mode}; {cam_txt}): '
           f'{horizon_note(horizon_y)}. Check on the photo that the green lines follow the lane markings.')
    weak = weak_sides(fr)
    if weak:
        which = ' and '.join(f'{s} line (inlier ratio {r:.2f})' for s, r in weak)
        txt += (f' Weak support: {which}, below {MIN_SUPPORT_RATIO:.2f}: most candidate pixels near '
                + ('these lines lie off them' if len(weak) > 1 else 'that line lie off it')
                + ', typical of curbs, poles or vegetation rather than paint, so '
                + ('they are' if len(weak) > 1 else 'it is') + ' probably wrong.')
    return txt


def _analyze(img, src_wh, df, use_lanes, use_objects, use_signs, use_cnn, show_stages,
             cfg_path, lane_w, obj_w, refs_dir, device,
             box_mode, hide_bg, det_thr, sw_thr, min_side, *vals, show_gaps=False):
    """Shared body of analyze / analyze_ui: the 14 analyze outputs followed by the explain dropdown,
    Grad-CAM image, Grad-CAM caption and explain state."""
    t_gui = time.perf_counter()
    if img is None:
        return (None, None, badge('warn', 'Upload a road photo or click one of the examples first.'),
                None, None, None, None, None, None, None, None, gr.update(), gr.update(), None,
                gr.update(choices=[], value=None), None, '', {})
    cfg = copy.deepcopy(pipeline.load_config(_abs(cfg_path) or DEFAULT_CONFIG))
    cfg['lane']['patch_filter'] = bool(use_cnn)
    params = params_from_values(vals)
    slider_cam = gh.camera_from_params(params, gh.PIPELINE_WH, TOPVIEW_WH)
    obj_model = (cfg.get('demo') or {}).get('object_model')
    score, classify, notes = model_cache.get_seams(lane_w, obj_w, device, obj_model)
    timings_gui: dict = {}
    lines = []

    # ---- camera: slider first, auto vanishing point once as fallback. The lane result of the chosen camera is
    # kept (lane_fr) and reused by the full run below instead of a second identical lane pass. The camera must be
    # known before the boxes: sliding-window proposals search below its horizon.
    cam, cam_label, vp, lane_fr = (slider_cam, 'slider', None, None)
    if use_lanes:
        cam, cam_label, vp, lane_fr = choose_camera_fr(img, slider_cam, cfg, score, use_cnn, timings_gui)

    # ---- boxes
    props, box_rows = None, []
    if use_objects and box_mode in ('detector', 'sliding'):
        try:
            props, note = model_cache.get_proposals(img, box_mode, classify, cam, cfg, det_thr, sw_thr, min_side,
                                                    device, timings_gui)
            if note:
                notes.append(note)
            box_rows = [tuple(r) for r in props[BOX_HEADERS].itertuples(index=False)]
        except Exception as e:  # e.g. detector weights missing offline: say so, keep the rest running
            log.exception('auto proposals failed')
            notes.append(f'Automatic boxes failed ({type(e).__name__}: {e}); use Manual (click) boxes.')
            props = None
    elif use_objects:
        box_rows = boxes_list(df)
    box_df = (pd.DataFrame([('gui_image', *b) for b in box_rows], columns=pipeline.BOX_COLS)
              if box_rows else None)
    refs = model_cache.get_refs(refs_dir, cfg) if use_signs else None

    fr = pipeline.run(img, 'gui_image', box_df, cam, cfg, score_patches=score if use_cnn else None,
                      classify_crops=classify, refs=refs, lanes_from=lane_fr)
    if not use_lanes:
        # The lane path is cheap and always runs inside pipeline.run; hiding it here only changes
        # what is drawn, and the status says so instead of pretending lanes were found.
        fr.lane_polylines = {s: None for s in pipeline.SIDES}
        fr.lanes = {s: None for s in pipeline.SIDES}
        fr.lane_status = 'hidden'
    out_dir = model_cache.new_run_dir()   # one folder per run under a per-process root; only the last KEEP_RUN_DIRS kept
    paths = pipeline.export(fr, img, out_dir)  # JSON and CSV keep every box, background included
    top = cv2.imread(paths['topview'])

    # Overlay for display: background-class boxes are either hidden or drawn thin and dim, so the
    # vehicles stand out; the exported CSV still lists them.
    is_bg = ((fr.boxes['status'] == 'processed') & (fr.boxes['predicted_class'] == 'background')
             if len(fr.boxes) else pd.Series(dtype=bool))
    fr_vis = copy.copy(fr)
    fr_vis.boxes = fr.boxes[~is_bg] if len(fr.boxes) else fr.boxes
    overlay = pipeline.render_overlay(fr_vis, img)
    if len(fr.boxes) and not hide_bg:
        overlay = _draw_background_boxes(overlay, fr.boxes[is_bg])

    # ---- horizon check (one VP per image, image_vp): needed by the lane badge and by the distance rule
    calib_cam = camera_is_calibrated(src_wh, params, cam_label)
    horizon_off, horizon_y = False, None
    if use_lanes or calib_cam:
        t_h = time.perf_counter()
        horizon_off, horizon_y = horizon_mismatch([img])
        timings_gui['gui.horizon_check'] = (time.perf_counter() - t_h) * 1000

    # ---- distances (rsa/distance.py): metres only with the calibrated TuSimple camera
    calibrated = calib_cam and not horizon_off
    is_veh = ((fr.boxes['status'] == 'processed') & ~is_bg).values if len(fr.boxes) else np.zeros(0, bool)
    dist_col = ['' for _ in range(len(fr.boxes))]
    gap_col = ['' for _ in range(len(fr.boxes))]
    n_metres, lead_txt = 0, ''
    if len(fr.boxes) and is_veh.any():
        veh = fr.boxes[is_veh]
        if calibrated:
            t_d = time.perf_counter()
            try:
                dists = box_distances(veh, veh['predicted_class'].astype(str), cfg, src_wh)
            except Exception as e:  # never lose the rest of the result over the distance step
                log.exception('distance estimate failed')
                notes.append(f'Distance estimate failed ({type(e).__name__}: {e}).')
                dists = [{'distance_m': np.nan, 'method': 'none', 'flags': ['failed']}] * len(veh)
            timings_gui['gui.distances'] = (time.perf_counter() - t_d) * 1000
            from rsa import distance as distance_mod
            gaps = (distance_mod.lead_gaps(dists, list(veh['predicted_class'].astype(str)), distance_cfg(cfg))
                    if show_gaps else [{'gap_m': np.nan, 'lane': None, 'lead': False}] * len(dists))
            for j, (pos, r) in enumerate(zip(np.flatnonzero(is_veh), veh.itertuples())):
                dist_col[pos] = distance_text(dists[j])
                gap_col[pos] = gap_text(gaps[j])
                lab = dist_label(dists[j])
                n_metres += bool(lab)
                draw_distance_label(overlay, (r.x, r.y, r.width, r.height), join_labels(lab, distance_mod.gap_label(gaps[j])))
                if gaps[j]['lead'] and lab:
                    lead_txt = f'nearest vehicle in your lane: {lab} ahead'
        else:
            for pos in np.flatnonzero(is_veh):
                dist_col[pos] = NO_CALIB

    # ---- status lines
    if not use_lanes:
        lines.append(badge('info', 'Lanes: hidden (Lanes switched off).'))
    else:
        cam_txt = {'slider': 'camera: slider trapezoid (TuSimple by default)',
                   'auto': (f'camera: auto-estimated vanishing point ({vp[0]:.0f}, {vp[1]:.0f}), used because '
                            'the slider trapezoid did not give both boundaries' if vp else ''),
                   'slider_failed_no_vp': 'camera: slider trapezoid; the auto vanishing point estimate '
                                          'found no consistent lane lines',
                   'both_failed': ('camera: slider trapezoid; the auto vanishing point camera '
                                   + (f'({vp[0]:.0f}, {vp[1]:.0f}) ' if vp else '') + 'was tried too and also '
                                   'did not give both boundaries')}[cam_label]
        if fr.lane_status == 'ok':
            mode = 'CNN-filtered candidates' if use_cnn else 'classical candidates'
            if horizon_off:
                # Another camera than the calibrated TuSimple one: the fit may sit on curbs, poles or a wall (3 of
                # the 4 'ok' fits on the 6 sign_scenes road photos, CNN filter on), so it is never shown as confident.
                lines.append(badge('warn', uncalibrated_lane_text(fr, mode, cam_txt, horizon_y)))
            else:
                lines.append(badge('ok', f'Lanes: both ego-lane boundaries found ({mode}; {cam_txt}).'))
        elif fr.lane_status == 'insufficient_evidence':
            found = [s for s in pipeline.SIDES if fr.lanes.get(s) is not None]
            side = f' Only the {found[0]} boundary was found.' if found else ' No boundary was found.'
            lines.append(badge('warn', 'Lanes: insufficient evidence.' + side + f' ({cam_txt}.) Likely causes: no '
                               'visible painted markings, a curving road, or a camera far from the TuSimple '
                               'mounting; align the yellow trapezoid in Advanced settings → Road geometry.'))
        else:
            err = fr.info.get('errors', {}).get('lanes', '')
            lines.append(badge('bad', f'Lanes: {html.escape(fr.lane_status)} {html.escape(err)}'))

    n_bg = int(is_bg.sum()) if len(fr.boxes) else 0
    if not use_objects:
        lines.append(badge('info', 'Objects: switched off.'))
    elif box_mode == 'manual' and not box_rows:
        lines.append(badge('info', 'Objects (manual): no boxes yet. Click two opposite corners of a vehicle on the '
                           'preview to add a box, or switch Boxes to an Auto mode.'))
    elif not box_rows:
        src = 'detector' if box_mode == 'detector' else 'sliding window'
        lines.append(badge('info', f'Objects (auto, {src}): no vehicle proposals above the threshold.'))
    else:
        proc = fr.boxes[fr.boxes['status'] == 'processed']
        veh = proc[proc['predicted_class'] != 'background']['predicted_class'].value_counts()
        per = ', '.join(f'{v} {k}' for k, v in veh.items()) or 'none'
        src = {'detector': f'{len(box_rows)} proposals from the pretrained COCO detector (proposal step only)',
               'sliding': f'{len(box_rows)} sliding windows kept by our CNN',
               'manual': f'{len(box_rows)} manual boxes'}[box_mode]
        bg_txt = f'; {n_bg} rejected as background' + (' (hidden)' if hide_bg else ' (dim gray)') if n_bg else ''
        lines.append(badge('ok' if len(proc) == len(fr.boxes) else 'warn',
                           f'Objects: {src}; class from OUR CNN: {per}{bg_txt}.'))
        if box_mode == 'sliding':
            lines.append(badge('info', 'Sliding window uses only our crop CNN, which was not trained as a detector: '
                               'expect extra boxes on road texture and signs and misses on far cars.'))
    if use_objects and is_veh.any():
        if calibrated:
            lines.append(badge('ok', f'Distances: {n_metres} of {int(is_veh.sum())} vehicles in metres, flat-road '
                               'ground plane of the calibrated TuSimple camera (runs/E8); "~ m*" = size prior '
                               'fallback. Approximate: about 1 px of box-bottom error is several metres far away.'))
            if show_gaps:
                lines.append(badge('info', 'Gaps: "gap N m" = bumper-to-bumper distance to the next vehicle ahead in the '
                                   'same lane (lane from the lateral position, 3.7 m lanes, camera near its lane centre, '
                                   'straight road; assumed class lengths; only from vehicles within 50 m)'
                                   + (f'; {lead_txt}.' if lead_txt else '.')))
        else:
            why = (horizon_note(horizon_y) if calib_cam and horizon_off
                   else 'the photo was resized to 1280x720' if src_wh is not None and tuple(src_wh) != gh.PIPELINE_WH
                   else 'the auto vanishing point camera is in use' if cam_label == 'auto'
                   else 'the trapezoid differs from the TuSimple camera' if src_wh is not None
                   else 'the photo size is unknown')
            lines.append(badge('info', f'Distances: {NO_CALIB}. Metres need the TuSimple camera geometry '
                               f'(a 1280x720 dash-cam frame with the default trapezoid); here {why}.'))
    if not use_signs:
        lines.append(badge('info', 'Signs: switched off.'))
    elif refs is None:
        lines.append(badge('warn', f'Signs: no reference images in {html.escape(str(refs_dir))}.'))
    else:
        names = [str(r['ref_id']) for r in refs]
        matched = [str(s['ref_id']) for s in fr.signs if s.get('status') == 'matched']
        lines.append(badge('ok' if matched else 'info',
                           f'Signs: searched {len(names)} reference signs ({html.escape(", ".join(names))}) over the '
                           f'whole image with SIFT; {len(matched)} matched'
                           + (f' ({html.escape(", ".join(matched))}).' if matched else '.')
                           + ' Only these references can match; add photos to the reference folder for more.'))
    for n in notes:
        lines.append(badge('warn', html.escape(n)))

    # ---- tables
    bt = fr.boxes.drop(columns=['image_id']).reset_index(drop=True) if len(fr.boxes) else pd.DataFrame(
        columns=['x', 'y', 'width', 'height', 'predicted_class', 'score', 'status'])
    if props is not None and len(props) == len(bt):
        bt['proposal_label'] = props['proposal_label'].astype(str).values
        bt['proposal_score'] = props['proposal_score'].astype(float).round(3).values
    else:
        bt['proposal_label'] = 'manual' if len(bt) else []
        bt['proposal_score'] = np.nan if len(bt) else []
    if len(bt):
        bt['score'] = pd.to_numeric(bt['score'], errors='coerce').astype(float).round(3)
        bt.loc[is_bg.values, 'status'] = 'rejected: background'
        for c in BOX_HEADERS:
            bt[c] = bt[c].astype(float).round(1)
    bt['distance'] = dist_col if len(bt) else []
    bt[GAP_COL] = gap_col if len(bt) else []
    cols = TABLE_COLS[:TABLE_COLS.index('distance') + 1] + [GAP_COL] + TABLE_COLS[TABLE_COLS.index('distance') + 1:]
    bt = bt[cols if show_gaps else TABLE_COLS]
    st = pd.DataFrame([{'reference': s.get('ref_id'), 'status': s.get('status'), 'matches': s.get('n_matches'),
                        'inliers': pipeline._count(s.get('inliers'))} for s in fr.signs],
                      columns=['reference', 'status', 'matches', 'inliers'])

    stages = (None, None, None, None)
    if show_stages:
        t_st = time.perf_counter()
        stages = stage_images(img, cam, cfg, score)
        timings_gui['gui.stages'] = (time.perf_counter() - t_st) * 1000
    timings_gui['gui.total (everything above)'] = (time.perf_counter() - t_gui) * 1000
    tt = pd.DataFrame([{'stage': k, 'ms': round(v, 1)} for k, v in list(fr.timings_ms.items()) + list(timings_gui.items())])
    lines.append(f'<div class="rsa-time">Total {timings_gui["gui.total (everything above)"]:.0f} ms '
                 f'(pipeline {fr.timings_ms.get("total", float("nan")):.0f} ms; details in the Timings tab)</div>')

    shown = box_rows if (box_mode != 'manual' or not use_objects) else boxes_list(df)
    table = boxes_frame(shown) if (box_mode != 'manual') else gr.update()
    prev_img = preview(img, params, shown, cam=None if cam_label != 'auto' else cam)

    # ---- Grad-CAM state: every classified row of the box table can be explained; default = first vehicle
    ex = {'rows': {}, 'choices': [], 'crop': int(cfg['object'].get('crop', 64)),
          'pad': float(cfg['object'].get('pad', 0.10))}
    if len(bt) and classify is not pipeline.dummy_crop_classifier:
        for i, r in bt.iterrows():
            if fr.boxes['status'].iloc[i] != 'processed':
                continue
            raw = fr.boxes.iloc[i]           # exact box (the table is rounded; small crops are sensitive to it)
            ex['rows'][int(i)] = {'box': (float(raw.x), float(raw.y), float(raw.width), float(raw.height)),
                                  'label': str(r.predicted_class), 'score': float(r.score)}
            ex['choices'].append((f'Box {i + 1}: {r.predicted_class} {float(r.score):.3f}', int(i)))
        veh_rows = [int(i) for i in np.flatnonzero(is_veh)]
        if ex['rows']:
            ex['default'] = veh_rows[0] if veh_rows else next(iter(ex['rows']))
    explain = _explain_outputs(img, ex, obj_w)
    return (to_rgb(overlay), to_rgb(top), '\n'.join(lines), bt, st, tt,
            [paths['geometry'], paths['predictions']], *stages, table, prev_img, cam, *explain, ex)


def on_stages(img, show, cam, cfg_path, lane_w, obj_w, device, *vals):
    """Fill the stage panels when the checkbox is switched on AFTER an Analyze (before this,
    ticking it did nothing until the next Analyze, so the four panels stayed empty)."""
    if not show or img is None:
        return (None, None, None, None)
    cfg = copy.deepcopy(pipeline.load_config(_abs(cfg_path) or DEFAULT_CONFIG))
    if cam is None:
        cam = gh.camera_from_params(params_from_values(vals), gh.PIPELINE_WH, TOPVIEW_WH)
    score, _, _ = model_cache.get_seams(lane_w, obj_w, device, (cfg.get('demo') or {}).get('object_model'))
    return stage_images(img, cam, cfg, score)


def load_example_g(show_gaps, path, mode, *rest):
    """UI entry for an example click: the "Gap to car ahead" checkbox first, then the load_example inputs."""
    return load_example(path, mode, *rest, show_gaps=bool(show_gaps))


def load_example(path, mode, *rest, show_gaps=False):
    """Example click: load the sample, preload its boxes from samples/boxes.csv (used in Manual
    mode), analyze at once. Outputs: image, clicks, original (w, h), then the analyze_ui outputs."""
    img, msg, wh = load_image_wh(path, mode)
    stem = os.path.splitext(os.path.basename(path))[0] if path else ''
    rows = SAMPLE_BOXES[SAMPLE_BOXES['image_id'].astype(str) == stem]
    boxes = [tuple(float(v) for v in r) for r in rows[BOX_HEADERS].itertuples(index=False)]
    df = boxes_frame(boxes)
    out = list(analyze_ui(img, wh, df, *rest, show_gaps=show_gaps))
    if isinstance(out[11], dict):  # manual mode leaves the table alone: show the sample boxes
        out[11] = df
    return (img, [], wh, *out)


def kpi_ui(status_html, box_table=None, sign_table=None, timings_table=None):
    """KPI cards (lanes, vehicles, signs, time) from outputs analyze_ui already returned: the status HTML
    and the box, sign and timings tables. Chained with .then() after every analysis; nothing is recomputed,
    so the cards always agree with the tables (rsa/gui/kpi.py)."""
    return ui_kpi.kpi_html(ui_kpi.image_kpis(status_html, box_table, sign_table, timings_table))
