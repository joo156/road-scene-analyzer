"""Thermal tab (its own model and rules): one FLIR-style 8-bit thermal frame -> boxes classified by the E13
thermal CNN.

Separate from the Image and Video tabs: it reads only the `thermal:` block of configs/demo.yaml, loads only the E13
thermal CNN (rsa.thermal) and keeps its own caches (below). The one shared piece is the pretrained COCO proposal
detector (rsa.box_proposals cache, read-only), asked here for people / bicycles / cars instead of vehicles.
"""
from __future__ import annotations

import glob
import html
import logging
import os
import threading
import time

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from rsa import box_proposals as props_mod
from rsa import thermal as thermal_mod
from rsa.gui import components as ui_c
from rsa.gui import kpi as ui_kpi
from rsa.gui import model_cache
from rsa.gui import settings
from rsa.gui.image_tab import badge, boxes_frame, boxes_list, to_rgb
from rsa.gui.settings import ROOT, _abs, detector_input_size

log = logging.getLogger('rsa.app')


# ---------------------------------------------------------------- thermal tab (its own model and rules)
# Separate from the Image and Video tabs: it reads only the `thermal:` block of configs/demo.yaml, loads only the E13
# thermal CNN (rsa.thermal) and keeps its own caches. The one shared piece is the pretrained COCO proposal detector
# (rsa.box_proposals cache, read-only), asked here for people / bicycles / cars instead of vehicles.

THERMAL_CFG = thermal_mod.gui_config(settings.BASE_CFG)
THERMAL_SAMPLES = os.path.join(ROOT, 'data', 'flir_samples')   # 11 FLIR ADAS v2 test frames, in the repository
THERMAL_COLORMAPS = [('Inferno', 'inferno'), ('Turbo', 'turbo'), ('Hot', 'hot'), ('Gray', 'gray')]
THERMAL_BOX_MODES = [('Detector', 'detector'), ('Manual', 'manual')]
THERMAL_TIME_COLS = ['stage', 'ms']
_THERMAL_MODELS: dict = {}
_THERMAL_PROPS: dict = {}     # last detector proposals per (frame hash, settings): display toggles do not rerun it
_THERMAL_LOCK = threading.Lock()


def thermal_enabled(cfg=None) -> bool:
    """thermal.enabled of the GUI config (default true); false hides the Thermal tab."""
    return thermal_mod.gui_config(cfg if cfg is not None else settings.BASE_CFG)['enabled']


def thermal_samples() -> list:
    """The example frames (data/flir_samples/*.jpg|png, part of the repository), or [] when the folder is missing."""
    if not os.path.isdir(THERMAL_SAMPLES):
        return []
    return sorted(p for p in glob.glob(os.path.join(THERMAL_SAMPLES, '*'))
                  if p.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')))


def thermal_model_info(tcfg=None) -> dict:
    """The thermal weights the tab uses NOW (rsa.thermal.choose_thermal_weights: best VALIDATION macro-F1 among
    runs/thermal_*_s*/, or the thermal.weights path). Called on every analysis and page load, so weights unpacked
    while the GUI runs are found without a restart. Paths relative to the project for display."""
    info = thermal_mod.choose_thermal_weights(tcfg or THERMAL_CFG, ROOT)

    def rel(p):
        return os.path.relpath(p, ROOT) if p and os.path.isabs(p) and p.startswith(ROOT) else p
    info = dict(info, weights_abs=info.get('weights'), weights=rel(info.get('weights')),
                candidates=[dict(c, weights=rel(c['weights'])) for c in info.get('candidates') or []])
    return info


def thermal_cards(info, tcfg=None):
    """(model status card HTML, Model tab HTML) for the current weights and E13 metrics."""
    tcfg = tcfg or THERMAL_CFG
    scores = thermal_mod.e13_test_scores(_abs(tcfg.get('metrics') or 'runs/E13/metrics.json'))
    return ui_c.thermal_model_card_html(info), ui_c.thermal_model_details_html(info, scores)


def thermal_model_ui():
    """Page load: refresh the model card and the Model tab (weights installed after start-up show at once)."""
    return thermal_cards(thermal_model_info())


def get_thermal_classifier(weights):
    """(classify, classes) of the thermal CNN, loaded once per weights file (mtime in the key), CPU."""
    key = (weights, os.path.getmtime(weights))
    with _THERMAL_LOCK:
        if key not in _THERMAL_MODELS:
            _THERMAL_MODELS.clear()
            _THERMAL_MODELS[key] = thermal_mod.load_thermal_classifier(weights, 'cpu')
        return _THERMAL_MODELS[key]


def thermal_detector_boxes(img3, tcfg, errors):
    """COCO detector proposals (person, bicycle, car by default) on the 3-channel gray frame, at the GUI detector
    input size (gui.detector_min_size), cached per frame. min_side 0 here: rsa.thermal.analyze_frame drops boxes
    below thermal.min_side and counts them. A detector failure is recorded in `errors` and gives no boxes."""
    classes = tuple(tcfg.get('proposal_classes') or thermal_mod.THERMAL_CLASSES)
    size = detector_input_size(settings.BASE_CFG)
    key = (model_cache._image_key(img3), classes, float(tcfg['det_score_thr']), float(tcfg['nms_iou']), size)
    with _THERMAL_LOCK:
        hit = _THERMAL_PROPS.get(key)
    if hit is not None:
        return hit.copy()
    try:
        props = props_mod.thermal_proposals(img3, classes, score_thr=float(tcfg['det_score_thr']), min_side=0,
                                            device='cpu', nms_iou=float(tcfg['nms_iou']), input_min_size=size)
    except Exception as e:  # e.g. detector weights not downloadable: say so, keep the frame
        log.exception('thermal detector failed')
        errors.append(f'{type(e).__name__}: {e}')
        return None
    with _THERMAL_LOCK:
        _THERMAL_PROPS.clear()
        _THERMAL_PROPS[key] = props
    return props.copy()


def thermal_manual_boxes(df):
    """Manual box table (x, y, width, height in px of the thermal frame) -> proposal DataFrame."""
    rows = boxes_list(df)
    out = pd.DataFrame(rows, columns=['x', 'y', 'width', 'height'], dtype=float)
    out['proposal_label'] = 'manual'
    out['proposal_score'] = np.nan
    return out


def _thermal_objects_line(res, box_mode, tcfg, det_errors):
    counts = thermal_mod.class_counts(res['table'])
    words = {'person': ('person', 'people'), 'bicycle': ('bicycle', 'bicycles'), 'car': ('car', 'cars')}
    found = [f'{counts[c]} {words[c][0] if counts[c] == 1 else words[c][1]}' for c in thermal_mod.THERMAL_CLASSES
             if counts[c]]
    what = ', '.join(found) if found else 'no person, bicycle or car'
    bg = f"; {counts['background']} rejected as background" if counts['background'] else ''
    if box_mode == 'manual':
        if not res['n_proposals']:
            return 'info', ('Objects (thermal CNN, manual boxes): no boxes yet. Add rows under Manual boxes (x, y, width, '
                            'height in px of the frame), or switch to Detector.')
        src = f"{res['n_proposals']} manual box(es)"
    else:
        if det_errors:
            return 'warn', ('Objects (thermal CNN): the COCO proposal detector could not run '
                            f'({html.escape(det_errors[0])}); use Manual boxes.')
        classes = ', '.join(tcfg.get('proposal_classes') or thermal_mod.THERMAL_CLASSES)
        src = (f"{res['n_proposals']} detector proposal(s) ({html.escape(classes)}, score &ge; "
               f"{float(tcfg['det_score_thr']):g})")
    small = (f", {res['n_small']} smaller than {int(tcfg.get('min_side', 16))} px skipped (the thermal CNN never saw "
             'smaller crops)') if res['n_small'] else ''
    return ('ok' if found else 'info'), f'Objects (thermal CNN): {what}{bg}. From {src}{small}.'


def on_thermal(path, box_mode='detector', colormap=None, hide_bg=True, manual_df=None):
    """Thermal tab, one frame -> (result RGB, original RGB, status HTML, box table, timings table, files,
    manual box table update, model card HTML, Model tab HTML).

    Pipeline (rsa.thermal.analyze_frame): read the frame as stored (gray stays gray; a colour image is converted
    to gray with a warning), propose boxes (COCO detector: person / bicycle / car, or the manual table), drop
    boxes below thermal.min_side, classify each crop with the thermal CNN (its class is the one shown), draw
    class-coloured boxes on the colour-mapped frame. Without thermal weights the frame is still shown and the
    status explains how to install them; nothing raises."""
    t_all = time.perf_counter()
    tcfg = dict(THERMAL_CFG, colormap=colormap or THERMAL_CFG['colormap'])
    info = thermal_model_info(tcfg)
    card, details = thermal_cards(info, tcfg)
    empty_t = pd.DataFrame(columns=THERMAL_TIME_COLS)
    if path is None:
        return (None, None, '', pd.DataFrame(columns=thermal_mod.THERMAL_COLS), empty_t, None, gr.update(), card,
                details)
    lines, timings_gui, det_errors = [], {}, []
    classify = classes = None
    if info.get('weights_abs'):
        t0 = time.perf_counter()
        try:
            classify, classes = get_thermal_classifier(info['weights_abs'])
            lines.append(badge('ok', f"Thermal model: {html.escape(str(info.get('run') or info['weights']))}"
                                     + (f" (validation macro-F1 {info['val_f1']:.3f}"
                                        + (f", best of {len(info['candidates'])} runs)" if len(info['candidates']) > 1
                                           else ')') if info.get('val_f1') is not None else '') + '.'))
        except Exception as e:
            log.exception('thermal weights failed to load')
            lines.append(badge('bad', f"Thermal model: {html.escape(str(info['weights']))} could not be loaded "
                                      f'({html.escape(type(e).__name__)}: {html.escape(str(e))}). No box is classified.'))
        timings_gui['gui.thermal_model'] = (time.perf_counter() - t0) * 1000
    else:
        lines.append(badge('warn', 'Thermal model: not installed. The frame is shown in the colour map, but no box is '
                                   'classified. How to install it: see the card at the top of this tab.'))
    raw = thermal_mod.read_thermal(path)
    if box_mode == 'manual':
        manual = thermal_manual_boxes(manual_df)

        def propose(img3):
            return manual
    else:
        def propose(img3):
            return thermal_detector_boxes(img3, tcfg, det_errors)
    res = thermal_mod.analyze_frame(raw, classify, classes, propose if classify is not None else None, tcfg,
                                    hide_background=bool(hide_bg))
    lines += [badge(k, html.escape(t)) for k, t in res['notes']]
    if res['img3'] is None:
        tt = pd.DataFrame([{'stage': k, 'ms': round(v, 1)} for k, v in res['timings'].items()], columns=THERMAL_TIME_COLS)
        return (None, None, '\n'.join(lines), pd.DataFrame(columns=thermal_mod.THERMAL_COLS), tt, None, gr.update(),
                card, details)
    if classify is not None:
        lines.append(badge(*_thermal_objects_line(res, box_mode, tcfg, det_errors)))
        if thermal_mod.class_counts(res['table'])['bicycle']:
            lines.append(badge('info', 'Bicycle: the FLIR test sets have few bicycles (113 boxes in the whole video '
                                       'test), so this is the least reliable class. Check those boxes by eye.'))
    lines.append(badge('info', 'Not in this tab: lanes, signs, distances and speed. There is no thermal camera '
                               'calibration; use the Image and Video tabs for those.'))
    # downloads: the overlay PNG and (with a model) the box CSV, in a fresh run folder like the image tab
    t0 = time.perf_counter()
    out_dir = model_cache.new_run_dir()
    files = [os.path.join(out_dir, 'thermal_overlay.png')]
    cv2.imwrite(files[0], res['overlay'])
    if classify is not None:
        files.append(os.path.join(out_dir, 'thermal_boxes.csv'))
        res['table'].to_csv(files[1], index=False)
    timings_gui['gui.thermal_files'] = (time.perf_counter() - t0) * 1000
    timings_gui['gui.thermal_total'] = (time.perf_counter() - t_all) * 1000
    lines.append(f'<div class="rsa-time">Total {timings_gui["gui.thermal_total"]:.0f} ms (details in the Timings '
                 'tab)</div>')
    tt = pd.DataFrame([{'stage': k, 'ms': round(v, 1)} for k, v in list(res['timings'].items())
                       + list(timings_gui.items())], columns=THERMAL_TIME_COLS)
    raw_a = np.asarray(raw)
    orig = raw_a if (raw_a.dtype == np.uint8 and raw_a.ndim == 3 and raw_a.shape[2] == 3) else res['img3']
    # detector boxes land in the manual table (edit them, then switch to Manual); manual mode keeps the user's rows
    manual_out = gr.update() if box_mode == 'manual' or classify is None else boxes_frame(
        res['table'][['x', 'y', 'width', 'height']].to_numpy(float).tolist())
    return (to_rgb(res['overlay']), to_rgb(orig), '\n'.join(lines), res['table'], tt, files, manual_out, card,
            details)


def thermal_kpi_ui(status_html, box_table=None, timings_table=None):
    """Thermal KPI cards (people, bicycles, cars, time) from on_thermal's status, box table and timings."""
    return ui_kpi.kpi_html(ui_kpi.thermal_kpis(status_html, box_table, timings_table))
