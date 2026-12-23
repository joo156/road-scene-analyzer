"""Model loading and per-process caches of the GUI (Image and Video tabs).

The CNN seams, SIFT references, Grad-CAM explainer, video models and the calibrated distance camera are loaded
once per weights file (the file mtime is in the key, so weights rewritten while the GUI runs are picked up), the
COCO detector proposals and the auto vanishing point once per image. preload_models fills the same caches in a
background thread at start-up; the locks make a handler wait instead of loading twice. new_run_dir gives every
analysis its own output folder under one per-process root (only the newest KEEP_RUN_DIRS are kept).

The tabs call these through the module (`model_cache.get_seams(...)`), so patching an attribute here changes the
behaviour everywhere. The Thermal tab keeps its own caches (rsa/gui/thermal_tab.py).
"""
from __future__ import annotations

import atexit
import copy
import glob
import hashlib
import logging
import os
import shutil
import tempfile
import threading
import time

import numpy as np

from rsa import box_proposals as props_mod
from rsa import pipeline
from rsa import video as video_mod
from rsa.gui import helpers as gh
from rsa.gui import settings
from rsa.gui.settings import DEMO_REFS, _abs, detector_input_size, distance_cfg

log = logging.getLogger('rsa.app')


KEEP_RUN_DIRS = 8   # Analyze output folders kept per process (download links of a still-open page keep working)


# ---------------------------------------------------------------- cached model loading

_SEAM_CACHE: dict = {}
_REF_CACHE: dict = {}
_PROP_CACHE: dict = {}  # last detector proposals per (image hash, settings): toggles do not rerun it
_VP_CACHE: dict = {}    # auto vanishing point per image hash: estimated once per image, not once per use
# preload_models fills the caches in a background thread while handlers may run: load each item once.
_SEAM_LOCK = threading.Lock()
_REF_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()
_RUN_DIRS = {'root': None, 'seq': 0}   # per-process output root (new_run_dir) and the last run number


def _cached(key, loader):
    """Load once per key. The key includes the file mtime, so weights rewritten by a training
    run that finishes while the GUI is open are picked up on the next Analyze."""
    if key not in _SEAM_CACHE:
        _SEAM_CACHE[key] = loader()
    return _SEAM_CACHE[key]


def get_seams(lane_w, obj_w, device, object_model):
    """(score_patches, classify_crops, notes). Missing weights fall back to the dummy seams of
    rsa.pipeline, with a visible note, so the GUI always produces a result."""
    notes = []
    lane_w, obj_w = _abs(lane_w), _abs(obj_w)
    if lane_w and os.path.exists(lane_w):
        from rsa import models
        with _SEAM_LOCK:   # preload_models may be loading the same weights right now
            score = _cached(('lane', lane_w, os.path.getmtime(lane_w), device),
                            lambda: models.make_patch_scorer(lane_w, models.get_device(device)))
    else:
        score = pipeline.dummy_patch_scorer
        notes.append(f'Lane CNN weights not found ({lane_w}): the CNN filter uses the all-ones dummy, '
                     'so it equals the classical result.')
    if obj_w and os.path.exists(obj_w):
        from rsa import models
        with _SEAM_LOCK:
            classify = _cached(('obj', obj_w, os.path.getmtime(obj_w), device, object_model),
                               lambda: models.make_crop_classifier(obj_w, models.get_device(device), object_model,
                                                                   logit_bias='auto', temperature='auto'))
    else:
        classify = pipeline.dummy_crop_classifier
        notes.append(f'Object CNN weights not found ({obj_w}): dummy classifier, every box is "car" with score 0.')
    return score, classify, notes


def get_refs(ref_dir, cfg):
    """SIFT references, computed once per folder (SIFT on references is the slow part of signs)."""
    ref_dir = _abs(ref_dir)
    if not ref_dir or not os.path.isdir(ref_dir):
        return None
    files = sorted(glob.glob(os.path.join(ref_dir, '*.png')) + glob.glob(os.path.join(ref_dir, '*.jpg')))
    if not files:
        return None
    key = (ref_dir, tuple((f, os.path.getmtime(f)) for f in files))
    with _REF_LOCK:   # preload_models may be computing the same references right now
        if key not in _REF_CACHE:
            from rsa import sign_matching
            sc = cfg['sign']
            kw = {'max_side': sc['max_ref_side']} if 'max_ref_side' in sc else {}
            _REF_CACHE[key] = sign_matching.load_references(ref_dir, sc.get('nfeatures', 2000), **kw)
        return _REF_CACHE[key]


def preload_models(device='cpu', cfg=None) -> threading.Thread:
    """Start a daemon thread that loads what the first Analyze needs, so it does not pay for it: the CNN seams
    (plus one tiny batch through each), the SIFT references and the COCO detector at the GUI input size, plus
    one warm-up detector inference on a small blank image (rsa.box_proposals.warm_up_detector). It fills the same
    caches with the same keys as the handlers (GUI defaults: demo.yaml paths, CPU), and the loads run under the
    same locks (_SEAM_LOCK, _REF_LOCK, proposals._DET_LOCK), so a photo dropped during preload waits instead of
    loading twice. A failure is only logged; the handlers then load lazily as before. Returns the thread."""
    cfg = cfg or settings.BASE_CFG

    def work():
        t0 = time.perf_counter()
        try:
            paths = cfg.get('paths') or {}
            score, classify, _ = get_seams(paths.get('lane_weights', ''), paths.get('object_weights', ''), device,
                                           (cfg.get('demo') or {}).get('object_model'))
            ps, cs = int(cfg['lane'].get('patch', {}).get('size', 32)), int(cfg['object'].get('crop', 64))
            score(np.zeros((1, ps, ps, 3), np.uint8))
            classify(np.zeros((1, cs, cs, 3), np.uint8))
            if get_refs(paths.get('refs', 'annotations/ref_signs'), cfg) is None:
                get_refs(DEMO_REFS, cfg)
            ms = props_mod.warm_up_detector(torch_device_name(device), detector_input_size(cfg))
            log.info('preload done in %.1f s (detector warm-up inference %.0f ms)', time.perf_counter() - t0, ms)
        except Exception:  # never break the GUI over a preload; the first Analyze loads lazily instead
            log.exception('preload failed; models load on the first Analyze instead')

    th = threading.Thread(target=work, name='rsa-preload', daemon=True)
    th.start()
    return th


def torch_device_name(device) -> str:
    from rsa import models
    return str(models.get_device(device))


_EXPLAIN_CACHE: dict = {}
_VIDEO_MODELS: dict = {}
_DIST_CAMERA: dict = {}


def get_explainer(obj_w):
    """(model, logit bias list or None, temperature or None) for Grad-CAM, loaded once per weights file.
    Same 'auto' bias and temperature files as get_seams, so the explained class and probability are the
    ones in the box table. CPU always (Grad-CAM on one 64x64 crop takes a few ms)."""
    obj_w = _abs(obj_w)
    if not obj_w or not os.path.exists(obj_w):
        return None
    key = (obj_w, os.path.getmtime(obj_w))
    if key not in _EXPLAIN_CACHE:
        from rsa import gradcam
        model, bias, temp = gradcam.load_explainer(obj_w, 'cpu', 'auto', 'auto')
        _EXPLAIN_CACHE[key] = (model, None if bias is None else np.asarray(bias, float).tolist(),
                               None if temp is None else float(temp))
    return _EXPLAIN_CACHE[key]


def get_video_models(cfg, lane_w, obj_w):
    """video.load_models once per weights pair (mtime in the key, like get_seams)."""
    lw, ow = _abs(lane_w), _abs(obj_w)
    for p in (lw, ow):
        if not p or not os.path.exists(p):
            raise FileNotFoundError(f'video mode needs trained weights; not found: {p}')
    key = (lw, os.path.getmtime(lw), ow, os.path.getmtime(ow), str(cfg.get('device')))
    if key not in _VIDEO_MODELS:
        _VIDEO_MODELS.clear()
        _VIDEO_MODELS[key] = video_mod.load_models(cfg, lw, ow)
    return _VIDEO_MODELS[key]


def distance_camera(cfg):
    """distance.build_camera for the calibrated TuSimple camera (configs/camera_tusimple.yaml), cached."""
    from rsa import distance
    dc = distance_cfg(cfg)
    key = (_abs(dc['camera']), repr(dc['distance'].get('calib')), dc['distance'].get('focal_px'))
    if key not in _DIST_CAMERA:
        c = copy.deepcopy(dc)
        c['camera'] = _abs(c['camera'])
        _DIST_CAMERA[key] = distance.build_camera(c)
    return _DIST_CAMERA[key]


def image_vp(img):
    """gh.estimate_vanishing_point(img), computed once per image (cache keyed by the pixel hash). One Analyze
    needs it in up to three places (auto camera, horizon check for the lane badge and the distances), about
    30 ms each on this Mac. Returns (x, y) or None."""
    key = _image_key(img)
    if key not in _VP_CACHE:
        if len(_VP_CACHE) > 32:
            _VP_CACHE.clear()
        _VP_CACHE[key] = gh.estimate_vanishing_point(img)
    return _VP_CACHE[key]


def _image_key(img):
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def get_proposals(img, box_mode, classify, cam, cfg, det_thr, sw_thr, min_side, device, timings):
    """Auto box proposals for the current mode. Returns (DataFrame PROPOSAL_COLS, note or '')."""
    t0 = time.perf_counter()
    if box_mode == 'detector':
        dev = torch_device_name(device)
        size = detector_input_size(cfg)   # gui.detector_min_size (512 in demo.yaml): faster on CPU
        key = (_image_key(img), float(det_thr), float(min_side), dev, size)
        if key not in _PROP_CACHE:
            if len(_PROP_CACHE) > 16:
                _PROP_CACHE.clear()
            _PROP_CACHE[key] = props_mod.clean_proposals(  # drop own-hood boxes and part duplicates (GUI only)
                props_mod.detector_proposals(img, float(det_thr), float(min_side), dev, input_min_size=size),
                (img.shape[1], img.shape[0]))
        out = _PROP_CACHE[key].copy()
        timings['gui.proposals.detector'] = (time.perf_counter() - t0) * 1000
        return out, ''
    oc = cfg['object']
    out = props_mod.sliding_window_proposals(img, classify, cam, score_thr=float(sw_thr), crop=int(oc.get('crop', 64)),
                                             pad=float(oc.get('pad', 0.10)), classes=tuple(oc['classes']))
    timings['gui.proposals.sliding_window'] = (time.perf_counter() - t0) * 1000
    note = '' if classify is not pipeline.dummy_crop_classifier else \
        'Sliding window needs the object CNN weights; the dummy classifier gives no confident windows.'
    return out, note


def new_run_dir(keep=KEEP_RUN_DIRS) -> str:
    """A fresh output folder for one Analyze: <root>/run_000001, run_000002, ... under ONE per-process root
    (tempfile.mkdtemp(prefix='rsa_gui_'), removed at exit via atexit). Only the newest `keep` run folders are
    kept: Gradio copies returned files into its own cache, but the download links of a still-open page point at
    the last few. Before this, every Analyze left a new rsa_gui_* folder in the temp dir forever."""
    with _RUN_LOCK:
        root = _RUN_DIRS['root']
        if root is None or not os.path.isdir(root):
            root = tempfile.mkdtemp(prefix='rsa_gui_')
            _RUN_DIRS['root'] = root
            atexit.register(shutil.rmtree, root, ignore_errors=True)
        _RUN_DIRS['seq'] += 1
        out = os.path.join(root, f'run_{_RUN_DIRS["seq"]:06d}')
        os.makedirs(out)
        runs = sorted((n for n in os.listdir(root) if n.startswith('run_') and n[4:].isdigit()),
                      key=lambda n: int(n[4:]))
        for old in runs[:-max(1, int(keep))]:
            shutil.rmtree(os.path.join(root, old), ignore_errors=True)
    return out
