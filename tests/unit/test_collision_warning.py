"""rsa.collision_warning: time-to-collision from box scale, noise guards, ego path, episodes, drawing.

Synthetic tracks with exact ground truth: a vehicle of real height 1.5 m seen with f = 1000 px at forward
distance Z(t) = z0 - v t has box height 1500 / Z(t) px, so its true TTC is Z(t) / v."""
import os

import numpy as np
import pytest
import yaml

from rsa import collision_warning, lanes

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
FC = dict(collision_warning.DEFAULTS)
FPS = 20.0


def _row(tid, h, observed=True, cx=640.0, bottom=600.0, aspect=1.2, label=1):
    w = aspect * h
    box = (cx - w / 2, bottom - h, w, h)
    return {'track_id': tid, 'x': box[0], 'y': box[1], 'width': w, 'height': h, 'label': label,
            'det_box': box if observed else None}


def _run(heights, observed=None, fc=FC, fps=FPS, in_path=True):
    st, infos = collision_warning.fcw_new(), []
    for k, h in enumerate(heights, start=1):
        obs = True if observed is None else observed[k - 1]
        st, info = collision_warning.fcw_step(st, [_row(1, h, obs)], k, fps, np.array([in_path]), fc)
        infos.append(info)
    return infos


def _closing(z0=30.0, v=10.0, n=50, fps=FPS):
    t = np.arange(1, n + 1) / fps
    z = z0 - v * t
    return 1500.0 / z, z / v


def test_settings_absent_block_is_off_and_defaults_merge():
    assert collision_warning.settings({}) is None and collision_warning.settings({'fcw': {'enabled': False}}) is None
    s = collision_warning.settings({'fcw': {'ttc_threshold_s': 2.0}})
    assert s['ttc_threshold_s'] == 2.0 and s['min_obs'] == FC['min_obs']
    with open(os.path.join(ROOT, 'configs', 'demo.yaml')) as f:
        demo = yaml.safe_load(f)
    assert collision_warning.settings(demo)['ttc_threshold_s'] == demo['fcw']['ttc_threshold_s']


def test_fit_ttc_exact_for_constant_closing_speed():
    h, true = _closing(n=20)
    f = collision_warning.fit_ttc(np.arange(1, 21) / FPS, h, FC)
    assert f['ok'] and f['ttc_s'] == pytest.approx(true[-1], rel=1e-6)
    assert f['rate'] == pytest.approx(1.0 / true[-1], rel=1e-6)      # d ln s / dt = 1 / TTC


def test_known_closing_speed_gives_right_ttc_and_warns():
    h, true = _closing(z0=30.0, v=10.0, n=50)                         # TTC 2.95 s -> 0.5 s
    infos = _run(h)
    for k in (15, 25, 40):                                             # after the window has filled
        assert infos[k - 1]['ttc'][1] == pytest.approx(true[k - 1], rel=0.02), k
    on = [i['warning'] for i in infos]
    first = on.index(True) + 1
    assert true[first - 1] < FC['ttc_threshold_s'] and not any(on[:9])
    assert all(on[first - 1:])                                         # stays on while closing in
    assert infos[-1]['warn_ids'] == [1] and infos[-1]['min_ttc_track'] == 1


def test_sparse_observations_decrement_between_fits():
    """Proposals every 5th frame: TTC is fitted on the observed frames and counts down in between."""
    h, true = _closing(z0=40.0, v=10.0, n=60)
    obs = [(k - 1) % 5 == 0 for k in range(1, 61)]
    infos = _run(h, obs)
    for k in (40, 42, 44, 50):
        assert infos[k - 1]['ttc'][1] == pytest.approx(true[k - 1], rel=0.03), k
    assert any(i['warning'] for i in infos)


@pytest.mark.parametrize('heights', [np.full(60, 80.0),                          # constant distance
                                     1500.0 / (10.0 + 8.0 * np.arange(1, 61) / FPS)])  # pulling away
def test_constant_or_shrinking_box_never_warns(heights):
    infos = _run(heights)
    assert not any(i['warning'] for i in infos)
    assert all(not np.isfinite(i['ttc'][1]) for i in infos)


def test_noisy_jitter_never_warns():
    """Box detector jitter (sigma 2 px on a 60 px box, 3 s) and a one-frame 15 % spike must not warn."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        h = 60.0 + rng.normal(0, 2.0, 60)
        assert not any(i['warning'] for i in _run(h)), seed
    spike = np.full(40, 60.0)
    spike[20] = 69.0
    assert not any(i['warning'] for i in _run(spike))
    short = 60.0 * np.array([1.0, 1.08, 1.17, 1.27])                  # short burst: too few observations
    assert not any(i['warning'] for i in _run(short))


def test_out_of_path_or_background_track_never_warns():
    h, _ = _closing(n=50)
    assert not any(i['warning'] for i in _run(h, in_path=False))
    st = collision_warning.fcw_new()
    warned = False
    for k, hh in enumerate(h, start=1):
        st, info = collision_warning.fcw_step(st, [_row(1, hh, label=0)], k, FPS, np.array([True]), FC, np.array([False]))
        warned |= info['warning']
    assert not warned


def test_banner_hold_and_episodes():
    h, _ = _closing(z0=30.0, v=10.0, n=40)
    heights = list(h) + [h[-1]] * 30                                   # then the vehicle stays at that distance
    infos = _run(heights)
    on = np.array([i['warning'] for i in infos])
    last_warn = max(k for k, i in enumerate(infos) if i['warn_ids'])
    assert on[last_warn + 1:last_warn + FC['hold_frames']].all() and not on[last_warn + FC['hold_frames'] + 1:].any()
    eps = collision_warning.episodes(on, FPS)
    assert len(eps) == 1 and eps[0]['end_frame'] == last_warn + FC['hold_frames']
    assert collision_warning.episodes([0, 1, 1, 0, 1]) == [{'start_frame': 2, 'end_frame': 3, 'n_frames': 2},
                                            {'start_frame': 5, 'end_frame': 5, 'n_frames': 1}]
    assert collision_warning.episodes([]) == []


def test_in_ego_path_lanes_corridor_and_horizon():
    cam = lanes.load_camera(os.path.join(ROOT, 'configs', 'camera_tusimple.yaml'))
    H_road, _ = lanes.road_homography(cam)
    exp = [142.2, 497.8]
    pts = np.array([[660, 600], [150, 600], [1260, 560], [660, 200], [640, 380]], float)
    both = {'left': (0.0, 142.2), 'right': (0.0, 497.8)}               # TOP lines x = a*y + b
    got = collision_warning.in_ego_path(pts, both, H_road, cam['topview_wh'], FC, exp)
    assert got.tolist() == [True, False, False, False, True]           # far point (y 380) is extrapolated
    corridor = collision_warning.in_ego_path(pts, {'left': None, 'right': None}, H_road, cam['topview_wh'], FC, exp)
    assert corridor.tolist() == got.tolist()
    left_only = collision_warning.in_ego_path(pts, {'left': (0.0, 142.2), 'right': None}, H_road, cam['topview_wh'], FC, exp)
    assert left_only.tolist() == got.tolist()
    shifted = {'left': (0.0, 497.8), 'right': (0.0, 853.4)}            # we drive one lane to the left
    assert not collision_warning.in_ego_path(pts[:1], shifted, H_road, cam['topview_wh'], FC, exp)[0]
    assert collision_warning.in_ego_path(np.zeros((0, 2)), both, H_road, cam['topview_wh'], FC, exp).shape == (0,)


def test_draw_banner_and_label():
    img = np.zeros((720, 1280, 3), np.uint8)
    rows = [_row(3, 120)]
    info = {'ttc': {3: 1.4}, 'in_path': {3: True}, 'warn_ids': [3], 'warning': True, 'min_ttc_s': 1.4}
    out = collision_warning.draw(img.copy(), rows, info, FC)
    assert (out[60:100, 600:680, 2] > 200).any()                       # red banner
    y1, x1 = int(rows[0]['y'] + rows[0]['height']), int(rows[0]['x'] + rows[0]['width'])
    assert out[y1 + 4:y1 + 24, x1 - 60:x1].any()                       # TTC label under the box's right end
    assert not out[y1 + 4:y1 + 24, int(rows[0]['x']):int(rows[0]['x']) + 20].any()   # left end free (distance label)
    quiet = collision_warning.draw(img.copy(), rows, dict(info, warning=False, warn_ids=[], ttc={3: np.nan}), FC)
    assert not quiet.any()
