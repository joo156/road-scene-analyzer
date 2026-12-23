"""GUI fixes (rsa.gui, 2026-12): honest lane badge with an uncalibrated camera, one vanishing point per image,
detector input size from the config + background preload, no second lane pass, bounded temp folders.

Real photos: annotations/sign_scenes/*.jpg (Wikimedia road photos in git, phone cameras, not the TuSimple camera).
Missing weights -> dummy seams, so these tests need no trained model and no dataset."""
import json
import os
import re
import tempfile
import warnings

import cv2
import numpy as np
import pandas as pd
import pytest

gr = pytest.importorskip('gradio')
warnings.filterwarnings('ignore')
from rsa import box_proposals  # noqa: E402
from rsa import pipeline  # noqa: E402
from rsa.gui import image_tab, model_cache, settings  # noqa: E402
from rsa.gui import helpers as gh  # noqa: E402
from rsa import lanes as lanes_mod  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VALS = [settings.DEFAULT_PARAMS[k] for k in gh.PARAM_KEYS]
DUMMY = ['configs/demo.yaml', 'runs/__missing__/lane.pt', 'runs/__missing__/obj.pt', 'annotations/ref_signs/demo', 'cpu']
SCENES = os.path.join(ROOT, 'annotations', 'sign_scenes')


def _photo(name):
    img, _, wh = image_tab.load_image_wh(os.path.join(SCENES, f'{name}.jpg'), 'crop')
    return img, wh


def _lane_badge(status_html):
    """(kind, text) of the first status line (the lane badge)."""
    first = status_html.split('\n')[0]
    kind = re.search(r'class="rsa-badge" data-kind="(\w+)"', first).group(1)   # rsa.gui.components.badge_html
    return kind, re.sub('<[^>]+>', '', first)


def _lanes_only(img, wh, use_cnn=False, settings=DUMMY):
    return image_tab.analyze_ui(img, wh, image_tab.boxes_frame([]), True, False, False, use_cnn, False, *settings,
                          'manual', True, 0.4, 0.9, 16, *VALS)


def tusimple_like_road(seed=0):
    """Synthetic 1280x720 frame that matches the calibrated TuSimple camera: two solid lines that are the
    top-view columns lane.fit.expected_x mapped back to the image, so they meet at the camera's vanishing point."""
    cam = gh.camera_from_params(settings.DEFAULT_PARAMS, gh.PIPELINE_WH, settings.TOPVIEW_WH)
    _, H_inv = lanes_mod.road_homography(cam)
    img = np.full((720, 1280, 3), 95, np.uint8)
    img[:int(settings.DEFAULT_PARAMS['vp_y'])] = (200, 185, 160)
    for x in settings.BASE_CFG['lane']['fit']['expected_x']:
        (x0, y0), (x1, y1) = cv2.perspectiveTransform(np.array([[[x, 0.0]], [[x, 720.0]]]), H_inv).reshape(2, 2)
        at = lambda y: int(round(x0 + (x1 - x0) * (y - y0) / (y1 - y0)))
        cv2.line(img, (at(300), 300), (at(719), 719), (230, 230, 230), 12, cv2.LINE_AA)
    noise = np.random.default_rng(seed).normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def road_photo(w, h):
    """The non-TuSimple synthetic photo of tests/gui/test_handlers.py (lanes meet at the image centre)."""
    img = np.full((h, w, 3), 120, np.uint8)
    img[: h // 2] = (200, 170, 140)
    img += np.random.default_rng(0).integers(0, 10, img.shape, dtype=np.uint8)
    cv2.line(img, (int(0.2 * w), h - 1), (w // 2, h // 2), (255, 255, 255), max(2, w // 150))
    cv2.line(img, (int(0.8 * w), h - 1), (w // 2, h // 2), (255, 255, 255), max(2, w // 150))
    return gh.normalize_image(img)


# ---------------------------------------------------------------- fix 1: lane badge with an uncalibrated camera

def test_matching_horizon_keeps_the_green_lane_badge():
    img = tusimple_like_road()
    off, vy = image_tab.horizon_mismatch([img])
    assert not off and abs(vy - settings.DEFAULT_PARAMS['vp_y']) < image_tab.HORIZON_TOL_PX
    kind, text = _lane_badge(_lanes_only(img, (1280, 720))[2])
    assert kind == 'ok' and text.startswith('Lanes: both ego-lane boundaries found'), text


def test_uncalibrated_camera_lane_fit_is_a_warning_naming_the_camera():
    """neg_01: the slider (TuSimple) camera gives 'ok' on a photo whose horizon is row ~349, and the lines sit on
    empty asphalt and a sign pole. The badge must be a warning that names the camera and the horizon, and the
    weak-support check flags both lines (inlier ratios ~0.41 < 0.5)."""
    img, wh = _photo('neg_01')
    out = _lanes_only(img, wh)
    kind, text = _lane_badge(out[2])
    assert kind == 'warn', text
    assert 'both ego-lane boundaries found' not in text
    assert 'uncalibrated camera' in text and 'slider trapezoid' in text and 'vanishing point row 349' in text
    assert 'Weak support: left line' in text and 'right line' in text
    assert 'lanes: ok' not in text and out[0] is not None


def test_auto_camera_fit_with_good_support_is_still_a_warning_without_weak_sides():
    """neg_03: the auto vanishing-point camera gives the visually correct fit (inlier ratios ~0.7): still a
    warning (uncalibrated camera, check visually), but no weak-support sentence."""
    img, wh = _photo('neg_03')
    kind, text = _lane_badge(_lanes_only(img, wh)[2])
    assert kind == 'warn' and 'auto-estimated vanishing point (614, 546)' in text, text
    assert 'uncalibrated camera' in text and 'Weak support' not in text


def test_insufficient_evidence_badge_is_unchanged():
    img, wh = _photo('neg_04')
    kind, text = _lane_badge(_lanes_only(img, wh)[2])
    assert kind == 'warn' and text.startswith('Lanes: insufficient evidence. No boundary was found.'), text


def test_weak_sides_reads_the_fit_ratio_of_fitted_sides_only():
    fr = pipeline.FrameResult('x', (1280, 720), np.eye(3), {'left': (0.0, 150.0), 'right': None}, 'ok',
                                  {}, {}, pd.DataFrame(), [], {},
                                  info={'lane_info': {'fit': {'left': {'ratio': 0.31}, 'right': {'ratio': 0.2}}}})
    assert image_tab.weak_sides(fr) == [('left', 0.31)]                 # right has no line: nothing to flag
    assert image_tab.weak_sides(fr, min_ratio=0.3) == []
    fr.info = {}
    assert image_tab.weak_sides(fr) == []
    txt = image_tab.uncalibrated_lane_text(fr, 'classical candidates', 'camera: x', None)
    assert 'no vanishing point was found' in txt and 'Weak support' not in txt


def test_vanishing_point_is_estimated_once_per_image(monkeypatch):
    """neg_03 needs the VP for the auto camera AND for the horizon check: one estimate, reused, also by a
    second Analyze of the same image."""
    calls = []
    real = gh.estimate_vanishing_point
    monkeypatch.setattr(gh, 'estimate_vanishing_point', lambda im, *a, **k: calls.append(1) or real(im, *a, **k))
    monkeypatch.setattr(model_cache, '_VP_CACHE', {})
    img, wh = _photo('neg_03')
    out = _lanes_only(img, wh)
    assert len(calls) == 1 and 'auto-estimated' in out[2]
    _lanes_only(img, wh)
    assert len(calls) == 1
    assert model_cache.image_vp(img) == real(img)


# ---------------------------------------------------------------- fix 3: detector input size, preload

def test_detector_input_size_comes_from_the_gui_block():
    assert settings.detector_input_size(settings.BASE_CFG) == 512
    e1 = pipeline.load_config(os.path.join(ROOT, 'configs', 'E1.yaml'))
    assert 'gui' not in e1 and settings.detector_input_size(e1) == 512      # falls back to demo.yaml
    assert settings.detector_input_size({'gui': {'detector_min_size': None}}) is None
    assert settings.detector_input_size({'gui': {'detector_min_size': 640}}) == 640


def test_proposal_cache_key_includes_the_input_size(monkeypatch):
    seen = []
    fake = pd.DataFrame({'x': [100.0], 'y': [300.0], 'width': [80.0], 'height': [60.0], 'proposal_label': ['car'],
                         'proposal_score': [0.9]})

    def det(img, thr, min_side, dev, input_min_size=None):
        seen.append(input_min_size)
        return fake.copy()
    monkeypatch.setattr(box_proposals, 'detector_proposals', det)
    monkeypatch.setattr(model_cache, '_PROP_CACHE', {})
    img = road_photo(1600, 1200)
    for cfg in (settings.BASE_CFG, settings.BASE_CFG, {'gui': {'detector_min_size': 800}}):
        out, note = model_cache.get_proposals(img, 'detector', None, None, cfg, 0.4, 0.9, 16, 'cpu', {})
        assert len(out) == 1 and note == ''
    assert seen == [512, 800]                                       # second call with 512 came from the cache


def test_preload_loads_everything_in_a_daemon_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(model_cache, 'get_seams', lambda *a: calls.append(('seams', a)) or (
        lambda p: calls.append(('score', p.shape)), lambda c: calls.append(('classify', c.shape)), []))
    monkeypatch.setattr(model_cache, 'get_refs', lambda d, cfg: calls.append(('refs', d)) or [{'ref_id': 'x'}])
    monkeypatch.setattr(box_proposals, 'warm_up_detector', lambda dev, size: calls.append(('detector', dev, size)) or 1.0)
    th = model_cache.preload_models()
    assert th.daemon
    th.join(30)
    assert not th.is_alive()
    paths = settings.BASE_CFG['paths']
    assert calls == [('seams', (paths['lane_weights'], paths['object_weights'], 'cpu', 'object_cnn')),
                     ('score', (1, 32, 32, 3)), ('classify', (1, 64, 64, 3)), ('refs', paths['refs']),
                     ('detector', 'cpu', 512)]


def test_preload_failure_is_only_logged(monkeypatch, caplog):
    def boom(*a):
        raise RuntimeError('no weights here')
    monkeypatch.setattr(model_cache, 'get_seams', boom)
    th = model_cache.preload_models()
    th.join(30)
    assert 'preload failed' in caplog.text


# ---------------------------------------------------------------- fix 4: one lane pass, same GUI outputs

def _comparable(out):
    """Everything _analyze returns except timings: arrays, tables, status lines without the time line, the files'
    content (geometry JSON without timings_ms)."""
    geo = json.load(open(out[6][0]))
    geo.pop('timings_ms')
    return {'overlay': out[0], 'top': out[1], 'status': out[2].split('\n')[:-1], 'bt': out[3], 'st': out[4],
            'geo': geo, 'csv': open(out[6][1]).read(), 'stages': out[7:11], 'table': out[11], 'prev': out[12],
            'cam': out[13], 'explain_dd': out[14], 'ex': out[17]}


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k], b[k]
        if k in ('stages',):
            assert all(np.array_equal(i, j) for i, j in zip(x, y)), k
        elif k == 'cam':
            assert x.keys() == y.keys() and all(np.array_equal(np.asarray(x[c]), np.asarray(y[c])) for c in x), k
        elif isinstance(x, np.ndarray):
            assert np.array_equal(x, y), k
        elif isinstance(x, pd.DataFrame):
            pd.testing.assert_frame_equal(x, y, obj=k)
        else:
            assert x == y, k


@pytest.mark.parametrize('case', ['slider_ok', 'auto_camera', 'both_failed'])
def test_reused_lane_pass_gives_identical_gui_outputs(case, monkeypatch):
    """New path (camera check result reused by the full run) vs the old path (the full run computes the lanes
    again, emulated by dropping lanes_from): identical outputs, one lane pass fewer."""
    img, wh = {'slider_ok': lambda: (road_photo(1600, 1200), (1600, 1200)),
               'auto_camera': lambda: _photo('neg_03'),          # slider fails, the auto VP camera gives both lanes
               'both_failed': lambda: (road_photo(720, 1280), (720, 1280))}[case]()
    calls = []
    real_lanes = lanes_mod.run_lanes
    monkeypatch.setattr(lanes_mod, 'run_lanes', lambda *a, **k: calls.append(1) or real_lanes(*a, **k))
    args = (img, wh, image_tab.boxes_frame([(500, 400, 120, 90)]), True, True, True, True, True, *DUMMY,
            'manual', True, 0.4, 0.9, 16, *VALS)
    new = image_tab.analyze_ui(*args)
    n_new = len(calls)
    real_run = pipeline.run
    monkeypatch.setattr(pipeline, 'run', lambda *a, lanes_from=None, **k: real_run(*a, **k))
    calls.clear()
    old = image_tab.analyze_ui(*args)
    assert len(calls) == n_new + 1, (case, n_new, len(calls))    # stages on: 1 stage pass in both
    label = new[2].split('\n')[0]
    assert {'slider_ok': 'slider trapezoid', 'auto_camera': 'auto-estimated',
            'both_failed': 'was tried too'}[case] in label, label
    _assert_same(_comparable(new), _comparable(old))


def test_sliding_window_uses_the_chosen_camera_horizon(monkeypatch):
    """Sliding-window proposals need the camera's horizon, so the camera is still chosen before them: with the
    auto camera (neg_03, VP row 546) the windows are searched below row 546, not below the TuSimple 227."""
    seen = []
    monkeypatch.setattr(box_proposals, 'sliding_window_proposals',
                        lambda img, classify, cam, **k: seen.append(box_proposals._horizon_from_cam(cam, 720))
                        or box_proposals.empty_proposals())
    img, wh = _photo('neg_03')
    image_tab.analyze_ui(img, wh, image_tab.boxes_frame([]), True, True, False, False, False, *DUMMY, 'sliding', True,
                   0.4, 0.9, 16, *VALS)
    assert len(seen) == 1 and abs(seen[0] - 546) < 2


# ---------------------------------------------------------------- fix 5: bounded output folders

def test_repeated_runs_leave_at_most_8_run_folders(monkeypatch, tmp_path):
    registered = []
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    monkeypatch.setattr(model_cache, '_RUN_DIRS', {'root': None, 'seq': 0})
    monkeypatch.setattr(model_cache.atexit, 'register', lambda f, *a, **k: registered.append((f, a, k)))
    img = road_photo(1600, 1200)
    files = []
    for _ in range(11):
        out = image_tab.analyze(img, image_tab.boxes_frame([]), True, False, False, False, False, *DUMMY, 'manual', True,
                          0.4, 0.9, 16, *VALS)
        files.append(out[6])
    roots = [p for p in os.listdir(tmp_path) if p.startswith('rsa_gui_')]
    assert len(roots) == 1                                        # one root per process, not one folder per run
    root = os.path.join(tmp_path, roots[0])
    runs = sorted(os.listdir(root))
    assert len(runs) == model_cache.KEEP_RUN_DIRS == 8 and runs[0] == 'run_000004' and runs[-1] == 'run_000011'
    assert all(os.path.exists(p) for f in files[-8:] for p in f)  # the last 8 download links still work
    assert not any(os.path.exists(p) for f in files[:3] for p in f)
    assert len(registered) == 1 and registered[0][1] == (root,)  # atexit removes the root


def test_new_run_dir_recreates_a_deleted_root(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    monkeypatch.setattr(model_cache, '_RUN_DIRS', {'root': None, 'seq': 0})
    monkeypatch.setattr(model_cache.atexit, 'register', lambda *a, **k: None)
    d1 = model_cache.new_run_dir(keep=2)
    import shutil
    shutil.rmtree(os.path.dirname(d1))                            # e.g. a temp cleaner ran
    d2 = model_cache.new_run_dir(keep=2)
    assert os.path.isdir(d2) and os.path.dirname(d2) != os.path.dirname(d1)


# ---------------------------------------------------------------- fix 6: main.py demo without sample images

def test_demo_without_images_says_how_to_get_them(tmp_path):
    import main
    import yaml
    cfg = pipeline.load_config(os.path.join(ROOT, 'configs', 'demo.yaml'))
    (tmp_path / 'samples').mkdir()
    (tmp_path / 'samples' / 'boxes.csv').write_text('image_id,x,y,width,height\n')
    cfg['demo'] = {**cfg['demo'], 'images': str(tmp_path / 'samples'), 'boxes': str(tmp_path / 'samples' / 'boxes.csv')}
    p = tmp_path / 'demo.yaml'
    p.write_text(yaml.safe_dump(cfg))
    with pytest.raises(SystemExit) as e:
        main.main(['demo', '--config', str(p)])
    msg = str(e.value)
    assert 'tools/demo/make_samples.py' in msg and 'main.py predict --config' in msg and '--images <folder>' in msg
    assert msg.startswith('demo: no images in ')
