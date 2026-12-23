"""GUI video tab with the safety features (video_tab.on_video / on_video_g, KPI cards, report preview) on a synthetic
1280x720 TuSimple-camera clip (tests/helpers/synthetic_road.py): known ego speed, a lead vehicle closing in. Stub models
and a colour proposer keep it fast and deterministic; the handler code itself is the real one."""
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import yaml

gr = pytest.importorskip('gradio')
warnings.filterwarnings('ignore')
from rsa.gui import image_tab, layout, model_cache, settings, video_tab  # noqa: E402
from rsa import video  # noqa: E402
from rsa.gui import kpi  # noqa: E402
from tests.helpers import synthetic_road as sr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPEED = 20.0                                  # m/s = 72 km/h
STUBS = (lambda p: np.ones(len(p), np.float32),
         lambda c: np.tile(np.array([[0.05, 0.9, 0.03, 0.02]], np.float32), (len(c), 1)))


def _colour_propose(seen):
    def propose(img, vc, cam, probs_fn, classes, device):
        seen.append(vc.get('detector_min_size'))
        b, g, r = (img[:, :, k].astype(int) for k in range(3))
        ys, xs = np.nonzero((r > 120) & (g < 90) & (b < 90))
        if not len(xs):
            return pd.DataFrame(columns=['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score'])
        return pd.DataFrame({'x': [float(xs.min())], 'y': [float(ys.min())], 'width': [float(np.ptp(xs) + 1)],
                             'height': [float(np.ptp(ys) + 1)], 'proposal_label': ['car'], 'proposal_score': [0.9]})
    return propose


@pytest.fixture(scope='module')
def result(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('appvid')
    with open(os.path.join(ROOT, 'configs', 'demo.yaml')) as f:
        cfg = yaml.safe_load(f)
    cfg['camera'] = os.path.join(ROOT, cfg['camera'])
    frames, gt = sr.render_clip(cfg, n_frames=32, speed_mps=SPEED,
                                lead=dict(z0=26.0, closing_mps=9.0, height_m=1.5, width_m=1.8))
    src = sr.write_clip(frames, str(tmp / 'synthetic.mp4'))
    seen = []
    mp = pytest.MonkeyPatch()
    mp.setattr(model_cache, 'get_video_models', lambda cfg, lw, ow: STUBS)
    mp.setattr(video, 'propose', _colour_propose(seen))
    try:
        out = video_tab.on_video_g(False, src, 1, 32, 'detector', 0, 'auto', False, 10, True, 'configs/demo.yaml',
                             'x', 'y', 'annotations/ref_signs', progress=lambda *a, **k: None)
    finally:
        mp.undo()
    return out, seen, gt


def test_outputs_files_and_run_dir(result):
    (path, files, status, tracks, preview), seen, _ = result
    assert path and os.path.exists(path), status
    assert len(files) == 3 and files[2].endswith(video_tab.REPORT_NAME) and all(os.path.exists(f) for f in files)
    root = model_cache._RUN_DIRS['root']
    assert root and os.path.dirname(os.path.dirname(path)) == root          # new_run_dir, not a fresh mkdtemp
    assert os.path.basename(os.path.dirname(path)).startswith('run_')
    assert seen and set(seen) == {settings.detector_input_size(settings.BASE_CFG)} == {512}   # GUI detector input size
    fr = pd.read_csv(files[1])
    assert len(fr) == 32 and {'fcw_warning', 'speed_kmh'} <= set(fr)


def test_status_lines_and_kpis(result):
    (_, _, status, tracks, _), _, gt = result
    text = ' '.join(t for _, t in kpi.badges(status))          # plain text of the status cards
    assert 'Collision warning: 1 episode(s)' in text and 'Lowest in-path TTC' in text
    assert 'Ego speed: mean ' in text and 'Trip report: ready' in text
    assert 'Camera: TuSimple camera (camera_tusimple.yaml)' in text and 'Lane departure: 0 warning' in text
    cards = kpi.video_kpis(status, tracks)
    assert [c['key'] for c in cards] == ['frames', 'speed', 'tracks', 'ldw', 'fcw', 'ttc', 'egospeed', 'report']
    fcw_c, ttc_c, sp_c, rp_c = cards[4:]
    assert fcw_c['value'] == '1' and fcw_c['tone'] == 'bad'
    assert float(ttc_c['value']) == pytest.approx(np.nanmin(gt['ttc_s']), abs=0.25) and ttc_c['tone'] == 'bad'
    assert float(sp_c['value']) == pytest.approx(SPEED * 3.6, rel=0.04) and sp_c['unit'] == 'km/h'
    assert int(rp_c['value']) >= 1
    h = video_tab.video_kpi_ui(status, tracks)
    assert h.count('class="rsa-kpi"') == 8 and 'data-state="done"' in h


def test_report_preview_iframe(result, tmp_path):
    (_, files, _, _, preview), _, _ = result
    assert preview.startswith('<iframe') and 'sandbox=""' in preview and 'srcdoc="' in preview
    assert 'Trip safety report' in preview and 'https://' not in preview
    assert video_tab.report_preview(None) == video_tab.REPORT_IDLE == video_tab.report_preview([files[0], files[1]])


def test_uncalibrated_clip_says_speed_na():
    summ = {'n_frames': 10, 'fcw': {'episodes': 0, 'frames_warning': 0, 'threshold_s': 2.5, 'window_s': 1.0,
                                    'min_ttc_s': None},
            'egospeed': {'calibrated': False, 'mean_kmh': None}}
    lines = video_tab.video_safety_lines(summ, False)
    txt = ' '.join(t for _, t in kpi.badges('\n'.join(lines)))
    assert image_tab.NO_CALIB in txt and 'Ego speed:' in txt and 'Collision warning: 0 episode(s)' in txt
    cards = kpi.video_kpis('\n'.join([image_tab.badge('ok', 'Processed 10 frames (640x360, letterboxed to 1280x720) at 90 ms '
                                                'per frame (median 88); total 2.0 s.')] + lines))
    assert cards[6]['value'] == 'n/a' and cards[5]['value'] == '—' and cards[4]['tone'] == 'ok'
    assert video_tab.video_safety_lines({'n_frames': 3}, True) == []


def test_video_tab_wiring_has_report_output():
    demo = layout.build_ui()
    for bf in demo.fns.values():
        if getattr(bf.fn, '__name__', '') == 'on_video_g':
            assert len(bf.outputs) == 5 and len(bf.inputs) == 14


def test_over_limit_note_after_speed_limit_sign(monkeypatch):
    """A matched speed_limit_25 sign (25 mph = 40.2 km/h) and an ego speed of 70 km/h: note drawn and counted;
    30 km/h, or a sign match older than egospeed.limit_hold_s: nothing."""
    from rsa import ego_speed, pipeline
    corners = np.array([[900, 200], [980, 200], [980, 300], [900, 300]], float)
    monkeypatch.setattr(pipeline, '_sign_path', lambda img, refs, cfg, t, info: [
        {'status': 'matched', 'ref_id': 'speed_limit_25', 'corners_img': corners}])
    cfg = video_tab.video_cfg('configs/demo.yaml')
    img = np.full((720, 1280, 3), 90, np.uint8)
    for v, want in ((70.0, 1), (30.0, 0), (np.nan, 0)):
        stats, live = {}, {'speed_kmh': v, 'fps': 20.0}
        hook = video_tab.make_video_hook(cfg, ['ref'], 10, True, False, stats, live=live)
        out = hook(img, img.copy(), 1, [])
        assert stats['over_limit_frames'] == want and stats['limit']['ref_id'] == 'speed_limit_25'
        assert (out[640:710, 12:300] != 90).any() == bool(want)          # orange note at the bottom left
    stats, live = {}, {'speed_kmh': 70.0, 'fps': 20.0}
    hook = video_tab.make_video_hook(cfg, ['ref'], 1000, True, False, stats, live=live)
    hook(img, img.copy(), 1, [])                                            # sign matched on frame 1
    hook(img, img.copy(), 1 + int(20 * cfg['egospeed']['limit_hold_s']) + 1, [])  # long after: no longer in force
    assert stats['over_limit_frames'] == 1
    assert ego_speed.limit_from_ref('speed_limit_25') == pytest.approx(40.23, abs=0.01)
    assert ego_speed.limit_from_ref('wrong_way') is None and not ego_speed.over_limit(41.0, 40.23)


def test_stop_flag_is_per_session_and_reset_by_a_new_run(monkeypatch):
    """The Stop button sets only its own browser session's flag; starting a run clears it and hands it to
    on_video as should_stop; the button is wired outside the queue so it acts while the run is busy."""
    from types import SimpleNamespace
    from rsa.gui import layout, video_tab
    a, b = SimpleNamespace(session_hash='tab-a'), SimpleNamespace(session_hash='tab-b')
    video_tab.on_video_stop(a)
    assert video_tab.stop_event(a).is_set() and not video_tab.stop_event(b).is_set()
    captured = {}

    def fake_on_video(*args, should_stop=None, **kw):
        captured['before'] = should_stop()
        video_tab.on_video_stop(a)                      # the user presses Stop during the run
        captured['after'] = should_stop()
        return (None, None, 'status', None)
    monkeypatch.setattr(video_tab, 'on_video', fake_on_video)
    video_tab.on_video_g(False, 'clip.mp4', 5, 10, 'detector', 0, 'auto', False, 10, False,
                         'configs/demo.yaml', '', '', '', progress=lambda *x, **k: None, request=a)
    assert captured == {'before': False, 'after': True}   # cleared at start, set by Stop
    demo = layout.build_ui()
    stops = [bf for bf in demo.fns.values() if getattr(bf.fn, '__name__', '') == 'on_video_stop']
    assert len(stops) == 1 and stops[0].queue is False


def test_on_video_stopped_before_first_frame(tmp_path):
    """A Stop pressed before any frame was processed gives a clear message, not an error."""
    import os
    import cv2
    import numpy as np
    import pytest
    from rsa.gui import video_tab
    lane_w, obj_w = 'runs/lane_cnn_s0/best.pt', 'runs/object_cnn_noaug_s0/best.pt'
    if not (os.path.exists(lane_w) and os.path.exists(obj_w)):
        pytest.skip('trained weights missing')
    src = str(tmp_path / 'clip.mp4')
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*'mp4v'), 20, (1280, 720))
    for _ in range(3):
        w.write(np.full((720, 1280, 3), 100, np.uint8))
    w.release()
    out = video_tab.on_video(src, 5, 3, 'sliding', 0, 'auto', False, 10, False, 'configs/demo.yaml', lane_w, obj_w, '',
                             progress=lambda *a, **k: None, should_stop=lambda: True)
    assert out[0] is None and 'Stopped before the first frame' in out[2]
