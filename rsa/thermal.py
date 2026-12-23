"""Thermal (FLIR ADAS v2) helpers: input conversion, display, the thermal crop classifier, and the
small scoring helpers of E13 (domain-gap row, per-video sign test, day/night table).

Thermal frames are single-channel. The thermal object CNN is the unchanged ObjectCNN (3 input
channels): training replicated the 8-bit gray frame to 3 identical channels (rsa.data.read_thermal_bgr),
so inference must do the same (to_thermal_input). Colour maps are for DISPLAY only and never go into
the network.

The gradio wiring is in rsa/gui/thermal_tab.py (Thermal tab); its pure pipeline (config, weights choice, one frame) is the GUI
section at the end of this file. A caller does:
    classify, classes = load_thermal_classifier('runs/thermal_finetune_s0/best.pt')
    img3, status = to_thermal_input(frame)                 # gray, 3-channel or 16-bit raw
    rows = classify_thermal_boxes(img3, boxes, classify, classes)
    shown = thermal_display(img3)                          # inferno colour map for the viewer

The deployed thermal weights (runs/thermal_finetune_s1/best.pt) are committed with the repository.
"""
from __future__ import annotations

import numpy as np

STATUS_OK = 'ok'


def to_thermal_input(img) -> tuple[np.ndarray | None, str]:
    """Any thermal frame -> (BGR uint8 (H, W, 3) with three identical channels, status).

    Accepts gray (H, W) or (H, W, 1) uint8, 3- or 4-channel uint8 (a thermal JPEG decoded in colour, or
    a pseudo-colour image: reduced to its luminance, which for a gray-coded frame is the frame itself),
    and 16-bit raw frames (uint16, e.g. FLIR analyticsData TIFF), which get a simple linear stretch
    between the 1st and 99th percentile to 8 bit. The training data were FLIR's own AGC JPEGs, so a raw
    frame passed through this stretch is an approximation of that input, not the same thing.
    Bad input is a status, not an exception: (None, 'failed: <reason>').
    """
    import cv2
    if img is None:
        return None, 'failed: no image'
    a = np.asarray(img)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.ndim not in (2, 3) or a.size == 0 or (a.ndim == 3 and a.shape[2] not in (3, 4)):
        return None, f'failed: unsupported shape {a.shape}'
    if a.dtype != np.uint8:
        if not np.issubdtype(a.dtype, np.number):
            return None, f'failed: unsupported dtype {a.dtype}'
        f = a.astype(np.float64)
        if a.ndim == 3:
            f = f[:, :, :3].mean(2)
        finite = f[np.isfinite(f)]
        if finite.size == 0:
            return None, 'failed: no finite pixels'
        lo, hi = np.percentile(finite, [1, 99])
        scale = 255.0 / (hi - lo) if hi > lo else 0.0
        a = np.clip((np.nan_to_num(f, nan=lo) - lo) * scale, 0, 255).astype(np.uint8)
    if a.ndim == 3:
        a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_GRAY2BGR), STATUS_OK


def thermal_display(img, colormap: str = 'inferno') -> np.ndarray | None:
    """Thermal frame (anything to_thermal_input accepts) -> colour-mapped BGR uint8 for viewing.
    colormap: an OpenCV COLORMAP_* name ('inferno', 'jet', 'turbo', 'hot', ...). None if unusable."""
    import cv2
    img3, status = to_thermal_input(img)
    if img3 is None:
        return None
    cmap = getattr(cv2, f'COLORMAP_{str(colormap).upper()}', cv2.COLORMAP_INFERNO)
    return cv2.applyColorMap(img3[:, :, 0], cmap)


def load_thermal_classifier(weights_path: str, device=None, logit_bias=None, temperature='auto'):
    """Thermal object CNN -> (classify, classes).

    classify: uint8 (N, 64, 64, 3) crops (from to_thermal_input frames) -> (labels int64, scores float32),
    via rsa.models.make_crop_classifier (same loader as the RGB model; checkpoints are plain tensors so a
    file trained on Kaggle loads with weights_only=True here). classes: the checkpoint's class list
    (E13: background, person, bicycle, car, motorcycle). E13 reports plain argmax (logit_bias None).
    """
    import torch
    from rsa import models
    classify = models.make_crop_classifier(weights_path, models.get_device(device or 'cpu'), 'object_cnn',
                                           logit_bias=logit_bias, temperature=temperature)
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=True)
    return classify, list(ckpt.get('classes') or [])


def classify_thermal_boxes(img3, boxes, classify, classes, size: int = 64, pad: float = 0.10) -> list[dict]:
    """Classify boxes on one thermal frame.

    img3: BGR from to_thermal_input; boxes: iterable of (x, y, w, h) in image px (top-left origin).
    Returns one dict per box, input order: {'predicted_class', 'score', 'status'} with status
    'processed' or 'failed' (degenerate box or box fully outside the image; class None)."""
    from rsa import data
    out, crops, idx = [], [], []
    h_img, w_img = img3.shape[:2]
    for i, b in enumerate(boxes):
        x, y, w, h = (float(v) for v in b)
        inside = w > 0 and h > 0 and x < w_img and y < h_img and x + w > 0 and y + h > 0
        out.append({'predicted_class': None, 'score': float('nan'), 'status': 'failed'})
        if np.all(np.isfinite([x, y, w, h])) and inside:
            crops.append(data.letterbox_crop(img3, x, y, w, h, size=size, pad=pad))
            idx.append(i)
    if crops:
        labels, scores = classify(np.stack(crops))
        for i, lab, sc in zip(idx, labels, scores):
            out[i] = {'predicted_class': classes[int(lab)] if int(lab) < len(classes) else str(int(lab)),
                      'score': float(sc), 'status': 'processed'}
    return out


# ---------------------------------------------------------------- E13 scoring helpers

OTHER = '__other__'


def shared_class_metrics(y_true_names, y_pred_names, shared) -> dict:
    """Score predictions only on crops whose TRUE class is in `shared` (class names).

    Used for the domain-gap row: the RGB BDD model knows background / car / bus / motorcycle, the
    thermal test set has background / person / bicycle / car / motorcycle, so only crops of the shared
    classes can be scored. A prediction outside `shared` (e.g. 'bus', or 'person' for a thermal model)
    counts as wrong. Returns n, per-class n, accuracy, macro-F1 over the shared classes and per-class
    precision / recall / F1 (precision counts only predictions made on the scored crops).
    """
    from rsa import evaluate
    yt = np.asarray(y_true_names, dtype=object)
    yp = np.asarray(y_pred_names, dtype=object)
    shared = list(shared)
    m = np.isin(yt, shared)
    yt, yp = yt[m], np.where(np.isin(yp[m], shared), yp[m], OTHER)
    labels = shared + [OTHER]
    idx = {c: i for i, c in enumerate(labels)}
    met = evaluate.classification_metrics([idx[v] for v in yt], [idx[v] for v in yp], labels)
    pc = {c: met['per_class'][c] for c in shared}
    return {'n': int(m.sum()), 'n_per_class': {c: int((yt == c).sum()) for c in shared},
            'accuracy': float((yt == yp).mean()) if len(yt) else float('nan'),
            'macro_f1': float(np.mean([pc[c]['f1'] for c in shared])) if shared else float('nan'),
            'per_class': pc, 'shared_classes': shared}


def per_video_sign_test(correct_a, correct_b, videos) -> dict:
    """Cluster-aware check of a paired comparison on video frames.

    The FLIR test split is 8 continuous 30 fps videos, so neighbouring crops are near duplicates and a
    per-crop McNemar test treats thousands of dependent items as independent (p-values too small).
    Here each video is one unit: accuracy of a and b per video, then an exact two-sided sign test on
    the videos where they differ. correct_a, correct_b: bool arrays (same crops); videos: video id per
    crop. To pool seeds, concatenate the per-seed arrays (each video then averages over seeds).
    Returns per-video rows, n_b_better, n_a_better, n_tied and the sign-test p-value.
    """
    from scipy.stats import binomtest
    a, b, v = np.asarray(correct_a, bool), np.asarray(correct_b, bool), np.asarray(videos).astype(str)
    rows = []
    for vid in sorted(set(v.tolist())):
        m = v == vid
        rows.append({'video': vid, 'n_crops': int(m.sum()), 'acc_a': float(a[m].mean()),
                     'acc_b': float(b[m].mean()), 'diff_b_minus_a': float(b[m].mean() - a[m].mean())})
    nb = sum(r['diff_b_minus_a'] > 1e-12 for r in rows)
    na = sum(r['diff_b_minus_a'] < -1e-12 for r in rows)
    p = float(binomtest(nb, nb + na, 0.5).pvalue) if nb + na else 1.0
    return {'per_video': rows, 'n_videos': len(rows), 'n_b_better': int(nb), 'n_a_better': int(na),
            'n_tied': int(len(rows) - nb - na), 'sign_test_p': p}


def group_metrics(y_true, y_pred, groups, classes) -> list[dict]:
    """Accuracy and macro-F1 per group value (e.g. day / night / unknown), plus 'all' first.
    y_true / y_pred int class indices, groups one label per crop. Macro-F1 averages over classes present
    in that group's ground truth (a class with no crops at night would otherwise add a 0)."""
    from rsa import evaluate
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups).astype(str)
    out = []
    for g in ['all'] + sorted(set(groups.tolist())):
        m = np.ones(len(y_true), bool) if g == 'all' else groups == g
        if not m.any():
            continue
        met = evaluate.classification_metrics(y_true[m], y_pred[m], classes)
        present = [c for i, c in enumerate(classes) if (y_true[m] == i).any()]
        out.append({'group': g, 'n': int(m.sum()), 'accuracy': met['accuracy'],
                    'macro_f1_present': float(np.mean([met['per_class'][c]['f1'] for c in present]))
                    if present else float('nan'),
                    **{f'f1_{c}': met['per_class'][c]['f1'] for c in classes}})
    return out


# ---------------------------------------------------------------- checkpoint portability (Kaggle -> laptop)

def export_checkpoint_npz(weights_path: str) -> str:
    """Write <run>/best_state.npz (one float array per state_dict tensor) and <run>/best_meta.json (model_name,
    num_classes, normalize, classes, dtypes) next to a checkpoint. A fallback copy made on Kaggle: if a newer
    torch ever wrote a best.pt that the laptop's torch cannot open, rebuild_checkpoint_from_npz recreates it.
    Returns the npz path."""
    import json
    import os
    import torch
    ck = torch.load(weights_path, map_location='cpu', weights_only=True)
    d = os.path.dirname(weights_path)
    arrays = {k.replace('.', '__'): v.detach().cpu().numpy() for k, v in ck['state_dict'].items()}
    np.savez(os.path.join(d, 'best_state.npz'), **arrays)
    meta = {k: ck[k] for k in ('model_name', 'num_classes', 'normalize', 'classes')}
    meta['keys'] = list(ck['state_dict'])
    with open(os.path.join(d, 'best_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=1)
    return os.path.join(d, 'best_state.npz')


def rebuild_checkpoint_from_npz(run_dir: str, out_name: str = 'best.pt') -> str:
    """best_state.npz + best_meta.json (export_checkpoint_npz) -> a checkpoint saved by THIS torch, in the
    contract format (rsa.models.save_checkpoint). Returns its path."""
    import json
    import os
    import torch
    from rsa import models
    with open(os.path.join(run_dir, 'best_meta.json')) as fh:
        meta = json.load(fh)
    with np.load(os.path.join(run_dir, 'best_state.npz'), allow_pickle=False) as z:
        state = {k: torch.from_numpy(z[k.replace('.', '__')].copy()) for k in meta['keys']}
    model = models.build_model(meta['model_name'], int(meta['num_classes']))
    model.load_state_dict(state)
    path = os.path.join(run_dir, out_name)
    models.save_checkpoint(path, model, meta['model_name'], int(meta['num_classes']), meta['normalize'],
                           meta['classes'])
    return path


# ---------------------------------------------------------------- GUI (rsa.gui.thermal_tab): config, weights, one frame
# Pure functions (no gradio). The Thermal tab is separate from the Image / Video tabs: it reads only the `thermal:`
# block of configs/demo.yaml and its own weights, and never touches their models, caches or settings.

THERMAL_CLASSES = ('person', 'bicycle', 'car')     # E13 classes shown in the GUI (background aside)
THERMAL_COLS = ['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score', 'predicted_class', 'score', 'status']
# Box colours (BGR) on the colour-mapped frame: chosen to stand out on inferno's purple-orange-yellow.
CLASS_COLORS = {'person': (153, 211, 52), 'bicycle': (238, 211, 34), 'car': (253, 197, 147)}
BACKGROUND_COLOR = (150, 150, 150)
GUI_DEFAULTS = {'enabled': True, 'weights': 'auto', 'runs': 'runs', 'metrics': 'runs/E13/metrics.json',
                'colormap': 'inferno', 'proposal_classes': list(THERMAL_CLASSES), 'det_score_thr': 0.4,
                'min_side': 16, 'nms_iou': 0.6, 'crop': 64, 'pad': 0.10}
COLORMAPS = ('inferno', 'turbo', 'hot', 'gray')      # GUI choices; 'gray' = the white-hot frame itself
INSTALL_STEPS = ('.venv/bin/python tools/kaggle/driver.py download',
                 '.venv/bin/python tools/kaggle/driver.py unpack')


def gui_config(cfg: dict | None) -> dict:
    """The `thermal:` block of a GUI config merged over GUI_DEFAULTS. A config without the block gets the defaults
    (tab enabled, weights 'auto'); `enabled: false` hides the tab."""
    block = (cfg or {}).get('thermal') or {}
    out = dict(GUI_DEFAULTS)
    out.update({k: v for k, v in block.items() if v is not None or k == 'weights'})
    out['enabled'] = bool(out.get('enabled', True))
    return out


def _run_parts(name: str) -> tuple[str, int | None]:
    """'thermal_finetune_s2' -> ('finetune', 2); anything else -> (name, None)."""
    import re
    m = re.fullmatch(r'thermal_(.+)_s(\d+)', name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def run_val_score(run_dir: str) -> tuple[float | None, str]:
    """Best VALIDATION macro-F1 of a training run folder -> (score or None, source).

    rsa.training.train writes meta.json best_val_f1 (the val macro-F1 of the epoch saved as best.pt) and curves.csv
    (val_f1 per epoch, macro over the classes); meta.json is read first, the curves' maximum is the fallback.
    Test metrics (runs/E13/metrics.json) are never read here: the weights must not be chosen on the test set."""
    import json
    import math
    import os
    meta = os.path.join(run_dir, 'meta.json')
    if os.path.exists(meta):
        try:
            with open(meta) as fh:
                v = json.load(fh).get('best_val_f1')
            if v is not None and math.isfinite(float(v)):
                return float(v), 'meta.json best_val_f1'
        except (OSError, ValueError, TypeError):
            pass
    curves = os.path.join(run_dir, 'curves.csv')
    if os.path.exists(curves):
        try:
            import pandas as pd
            vals = pd.to_numeric(pd.read_csv(curves)['val_f1'], errors='coerce').dropna()
            if len(vals):
                return float(vals.max()), 'curves.csv max val_f1'
        except (OSError, ValueError, KeyError):
            pass
    return None, 'no validation record'


def discover_thermal_runs(runs_dir: str) -> list[dict]:
    """Every runs_dir/thermal_*_s*/ that holds best.pt, best validation macro-F1 first (runs without a validation
    record last; ties: arm name, then seed). One dict per run: run, arm, seed, weights, val_f1, source."""
    import glob
    import os
    out = []
    for d in sorted(glob.glob(os.path.join(runs_dir, 'thermal_*_s*'))):
        w = os.path.join(d, 'best.pt')
        if not os.path.isdir(d) or not os.path.isfile(w):
            continue
        name = os.path.basename(d)
        arm, seed = _run_parts(name)
        score, src = run_val_score(d)
        out.append({'run': name, 'arm': arm, 'seed': seed, 'weights': w, 'val_f1': score, 'source': src})
    out.sort(key=lambda r: (r['val_f1'] is None, -(r['val_f1'] or 0.0), r['arm'], r['seed'] if r['seed'] is not None
                            else 1 << 30))
    return out


def choose_thermal_weights(tcfg: dict, root: str = '.') -> dict:
    """Which thermal weights the GUI uses -> {'weights': path or None, 'run', 'val_f1', 'source', 'reason',
    'candidates', 'mode'}.

    tcfg['weights'] 'auto' (or empty): the run with the best VALIDATION macro-F1 among <runs>/thermal_*_s*/
    (discover_thermal_runs); never a test number. A path: that file (relative to root), used only if it exists."""
    import os
    runs_dir = tcfg.get('runs') or 'runs'
    runs_dir = runs_dir if os.path.isabs(runs_dir) else os.path.join(root, runs_dir)
    choice = tcfg.get('weights')
    if choice and str(choice).lower() != 'auto':
        p = str(choice) if os.path.isabs(str(choice)) else os.path.join(root, str(choice))
        if os.path.isfile(p):
            d = os.path.dirname(p)
            score, src = run_val_score(d)
            arm, seed = _run_parts(os.path.basename(d))
            return {'weights': p, 'run': os.path.basename(d), 'arm': arm, 'seed': seed, 'val_f1': score,
                    'source': src, 'mode': 'path', 'candidates': [],
                    'reason': f'set in configs/demo.yaml (thermal.weights: {choice})'}
        return {'weights': None, 'run': None, 'val_f1': None, 'source': '', 'mode': 'path', 'candidates': [],
                'reason': f'thermal.weights points to {choice}, which does not exist'}
    cands = discover_thermal_runs(runs_dir)
    if not cands:
        return {'weights': None, 'run': None, 'val_f1': None, 'source': '', 'mode': 'auto', 'candidates': [],
                'reason': f'no {os.path.relpath(runs_dir, root)}/thermal_*_s*/best.pt found'}
    best = cands[0]
    if best['val_f1'] is None:
        why = f'first of {len(cands)} run(s) by name: no run has a validation record (meta.json / curves.csv)'
    else:
        why = (f"best validation macro-F1 ({best['val_f1']:.3f}, {best['source']}) of {len(cands)} run(s); "
               'test scores are not used for this choice')
    return {**best, 'mode': 'auto', 'candidates': cands, 'reason': why}


def e13_test_scores(metrics_path: str) -> dict | None:
    """Test scores of E13 for the Model tab (information only, never used to pick weights) -> None when
    runs/E13/metrics.json is missing or unreadable, else {'sets': [{'set', 'label', 'n', 'rows': [{arm, seeds,
    accuracy, macro_f1, f1_<class>...} as (mean, std)]}], 'low_support': [...], 'classes': [...]}."""
    import json
    import os
    if not metrics_path or not os.path.isfile(metrics_path):
        return None
    try:
        with open(metrics_path) as fh:
            m = json.load(fh)
    except (OSError, ValueError):
        return None
    classes = [c for c in m.get('classes') or [] if c != 'background'] or list(THERMAL_CLASSES)
    keys = ['accuracy', 'macro_f1'] + [f'f1_{c}' for c in classes]

    def rows(summary):
        out = []
        for arm, s in (summary or {}).items():
            r = {'arm': arm, 'seeds': int((s.get('macro_f1') or {}).get('n') or 0)}
            for k in keys:
                v = s.get(k) or {}
                r[k] = (v.get('mean'), v.get('std'))
            out.append(r)
        return out
    sets = []
    if m.get('seed_summary'):
        sets.append({'set': 'test', 'label': 'video test (official video_thermal_test)', 'n': m.get('n_test'),
                     'rows': rows(m['seed_summary'])})
    ti = m.get('test_images') or {}
    if ti.get('seed_summary'):
        sets.append({'set': 'test_images', 'label': ti.get('label') or 'image test (official images_thermal_val)',
                     'n': ti.get('n'), 'rows': rows(ti['seed_summary'])})
    if not sets:
        return None
    return {'sets': sets, 'classes': classes, 'low_support': list(m.get('low_support_classes') or [])}


def read_thermal(path_or_array):
    """A thermal frame as stored: a path (read with cv2.IMREAD_UNCHANGED, so 8-bit gray stays one channel and
    16-bit raw stays 16 bit) or an array (returned as is). None if unreadable."""
    import cv2
    if path_or_array is None:
        return None
    if isinstance(path_or_array, np.ndarray):
        return path_or_array
    try:
        a = cv2.imread(str(path_or_array), cv2.IMREAD_UNCHANGED)
    except cv2.error:
        a = None
    if a is None:
        try:
            from PIL import Image
            with Image.open(str(path_or_array)) as im:
                a = np.asarray(im)
            if a.ndim == 3 and a.shape[2] >= 3:
                a = a[:, :, [2, 1, 0] + list(range(3, a.shape[2]))]   # PIL RGB(A) -> OpenCV BGR(A)
        except Exception:
            return None
    return a


def input_notes(raw) -> list[tuple[str, str]]:
    """What kind of frame this is, as (kind, text) status notes: kind 'ok' for an 8-bit single-channel (or
    three identical channels) frame, 'warn' for a colour image (RGB photo or colour-mapped thermal: converted to
    gray, so an RGB photo gives meaningless results and a colour-mapped thermal frame an unknown accuracy),
    'info' for 16-bit raw (stretched to 8 bit) and for a size other than FLIR ADAS's 640x512."""
    a = np.asarray(raw)
    h, w = a.shape[:2]
    notes = []
    gray = a.ndim == 2 or (a.ndim == 3 and a.shape[2] == 1)
    if not gray and a.ndim == 3 and a.shape[2] >= 3:
        c = a[:, :, :3].astype(np.int16)
        spread = np.abs(c - c.mean(axis=2, keepdims=True)).max(axis=2)
        gray = float(np.mean(spread > 6)) < 0.002          # JPEG chroma noise: a few px off by more than 6 levels
        if gray:
            notes.append(('ok', f'Input: {w}x{h} thermal frame stored as 3 identical channels (gray), as expected.'))
    elif gray:
        notes.append(('ok', f'Input: {w}x{h} single-channel thermal frame ({a.dtype}), as expected.'))
    if not gray:
        notes.append(('warn', f'Input: {w}x{h} COLOUR image, converted to gray. The thermal model only knows 8-bit '
                              'white-hot thermal frames: on an ordinary RGB photo its result is meaningless, and on a '
                              'colour-mapped thermal frame its accuracy is unknown.'))
    if a.dtype != np.uint8:
        notes.append(('info', f'Input: {a.dtype} raw values, stretched linearly between the 1st and 99th percentile to '
                              "8 bit; FLIR's own 8-bit frames (the training data) use their camera AGC instead."))
    if (w, h) != (640, 512):
        notes.append(('info', f'Frame size {w}x{h}: the model was trained on 640x512 FLIR ADAS frames; other sizes '
                              'work, but were not evaluated.'))
    return notes


def display_frame(img3, colormap: str = 'inferno') -> np.ndarray:
    """Colour-mapped BGR frame for the viewer ('gray' = the white-hot frame itself). Display only."""
    if str(colormap).lower() == 'gray':
        return img3.copy()
    return thermal_display(img3, colormap)


def rows_table(props, results) -> 'pd.DataFrame':
    """Proposal boxes + classify_thermal_boxes results -> THERMAL_COLS table (background: 'rejected: background')."""
    import pandas as pd
    rows = []
    for (_, p), r in zip(props.iterrows(), results):
        status = r['status']
        if status == 'processed' and r['predicted_class'] == 'background':
            status = 'rejected: background'
        rows.append({'x': round(float(p['x']), 1), 'y': round(float(p['y']), 1),
                     'width': round(float(p['width']), 1), 'height': round(float(p['height']), 1),
                     'proposal_label': p.get('proposal_label', ''),
                     'proposal_score': round(float(p['proposal_score']), 3)
                     if pd.notna(p.get('proposal_score', np.nan)) else np.nan,
                     'predicted_class': r['predicted_class'] or '',
                     'score': round(float(r['score']), 3) if np.isfinite(r['score']) else np.nan, 'status': status})
    return pd.DataFrame(rows, columns=THERMAL_COLS)


def draw_thermal_boxes(img, table, hide_background: bool = True) -> np.ndarray:
    """Class-coloured boxes with 'class score' labels on a copy of img (BGR). Background boxes: thin gray (or
    hidden); failed boxes are not drawn."""
    import cv2
    out = img.copy()
    h, w = out.shape[:2]
    th = max(1, int(round(min(h, w) / 256)))
    fs = max(0.4, min(h, w) / 1100)
    for _, r in table.iterrows():
        st = str(r['status'])
        if st == 'failed':
            continue
        bg = st.startswith('rejected')
        if bg and hide_background:
            continue
        x, y, bw, bh = (int(round(float(r[k]))) for k in ('x', 'y', 'width', 'height'))
        col = BACKGROUND_COLOR if bg else CLASS_COLORS.get(str(r['predicted_class']), (255, 255, 255))
        cv2.rectangle(out, (x, y), (x + bw, y + bh), (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.rectangle(out, (x, y), (x + bw, y + bh), col, 1 if bg else th, cv2.LINE_AA)
        if bg:
            continue
        sc = r['score']
        text = f"{r['predicted_class']} {float(sc):.2f}" if sc == sc else str(r['predicted_class'])
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y - 4 if y - tht - base - 4 >= 0 else min(h - 1, y + bh + tht + 4)
        cv2.rectangle(out, (x, ty - tht - 3), (min(w - 1, x + tw + 6), ty + base - 1), col, -1)
        cv2.putText(out, text, (x + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, fs, (12, 12, 12), 1, cv2.LINE_AA)
    return out


def analyze_frame(raw, classify, classes, propose, tcfg: dict, hide_background: bool = True) -> dict:
    """One thermal frame end to end (the Thermal tab's pipeline). No exception for bad input: a 'failed' note.

    raw: the frame as stored (read_thermal). classify / classes: load_thermal_classifier (None = model not
    installed: the frame is still shown, no box is classified). propose: img3 -> DataFrame with x, y, width,
    height, proposal_label, proposal_score (rsa.box_proposals.thermal_proposals, or the manual boxes), or None.
    Boxes with a short side below tcfg['min_side'] (E13 min_short_side) are skipped, since the thermal CNN never
    saw smaller crops. Returns {'img3', 'display', 'overlay', 'table', 'notes', 'timings', 'n_proposals',
    'n_small'}; timings in ms per stage."""
    import time

    import pandas as pd
    t_all = time.perf_counter()
    timings, notes = {}, []
    empty = pd.DataFrame(columns=THERMAL_COLS)
    if raw is None:
        return {'img3': None, 'display': None, 'overlay': None, 'table': empty, 'timings': timings, 'n_proposals': 0,
                'n_small': 0, 'notes': [('bad', 'Input: no thermal frame, or the file could not be read.')]}
    t0 = time.perf_counter()
    img3, status = to_thermal_input(raw)
    if img3 is None:
        return {'img3': None, 'display': None, 'overlay': None, 'table': empty, 'timings': timings, 'n_proposals': 0,
                'n_small': 0, 'notes': [('bad', f'Input: {status}.')]}
    notes += input_notes(raw)
    display = display_frame(img3, tcfg.get('colormap', 'inferno'))
    timings['thermal.input'] = (time.perf_counter() - t0) * 1000
    table, n_props, n_small = empty, 0, 0
    if classify is not None and propose is not None:
        t0 = time.perf_counter()
        props = propose(img3)
        timings['thermal.proposals'] = (time.perf_counter() - t0) * 1000
        if props is None:
            props = pd.DataFrame(columns=['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score'])
        props = props.reset_index(drop=True)
        n_props = len(props)
        if n_props:
            short = np.minimum(props['width'].astype(float), props['height'].astype(float))
            small = short < float(tcfg.get('min_side', 16))
            n_small = int(small.sum())
            props = props[~small].reset_index(drop=True)
        t0 = time.perf_counter()
        res = classify_thermal_boxes(img3, props[['x', 'y', 'width', 'height']].to_numpy(float), classify, classes,
                                     size=int(tcfg.get('crop', 64)), pad=float(tcfg.get('pad', 0.10)))
        timings['thermal.classify'] = (time.perf_counter() - t0) * 1000
        table = rows_table(props, res)
    t0 = time.perf_counter()
    overlay = draw_thermal_boxes(display, table, hide_background)
    timings['thermal.draw'] = (time.perf_counter() - t0) * 1000
    timings['thermal.total'] = (time.perf_counter() - t_all) * 1000
    return {'img3': img3, 'display': display, 'overlay': overlay, 'table': table, 'notes': notes,
            'timings': timings, 'n_proposals': n_props, 'n_small': n_small}


def class_counts(table) -> dict:
    """{'person': n, 'bicycle': n, 'car': n, 'background': n, 'failed': n} from a THERMAL_COLS table."""
    out = {c: 0 for c in (*THERMAL_CLASSES, 'background', 'failed')}
    if table is None or not len(table):
        return out
    st = table['status'].astype(str)
    cls = table['predicted_class'].astype(str)
    for c in THERMAL_CLASSES:
        out[c] = int(((st == 'processed') & (cls == c)).sum())
    out['background'] = int(st.str.startswith('rejected').sum())
    out['failed'] = int((st == 'failed').sum())
    return out
