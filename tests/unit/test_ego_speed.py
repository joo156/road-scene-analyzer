"""rsa.ego_speed: speed from road-plane motion on a synthetic road with a known ground displacement per frame.

The road texture is moved on the ground plane by speed / fps metres per frame and warped into the image with the
calibrated TuSimple plane homography (tests/helpers/synthetic_road.py), so the true speed is exact."""
import os

import numpy as np
import pytest
import yaml

from rsa import distance, ego_speed, lanes
from tests.helpers import synthetic_road as sr

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')


@pytest.fixture(scope='module')
def setup():
    with open(os.path.join(ROOT, 'configs', 'demo.yaml')) as f:
        cfg = yaml.safe_load(f)
    cfg['camera'] = os.path.join(ROOT, cfg['camera'])
    return cfg, distance.build_camera(cfg), lanes.load_camera(cfg['camera']), ego_speed.settings(cfg)


def _speeds(cfg, camera, cam, es, speed_mps, n=12, fps=20.0, lead=None, seed=0, cam_for_speed='same'):
    frames, gt = sr.render_clip(cfg, n_frames=n, fps=fps, speed_mps=speed_mps, lead=lead, seed=seed)
    st, out = ego_speed.speed_new(), []
    for f, b in zip(frames, gt['boxes']):
        st, r = ego_speed.speed_step(st, f, cam, [] if b is None else [b], camera if cam_for_speed == 'same' else None,
                                    es, fps)
        out.append(r)
    return out, gt


@pytest.mark.parametrize('kmh', [0.0, 30.0, 72.0, 110.0])
def test_known_ground_displacement_gives_right_speed(setup, kmh):
    cfg, camera, cam, es = setup
    out, _ = _speeds(cfg, camera, cam, es, kmh / 3.6)
    raw = np.array([r['raw_kmh'] for r in out[1:]])
    assert np.isfinite(raw).all() and np.isnan(out[0]['raw_kmh'])        # no pair on the first frame
    assert np.median(raw) == pytest.approx(kmh, abs=max(0.02 * kmh, 0.5))
    assert out[-1]['speed_kmh'] == pytest.approx(kmh, abs=max(0.02 * kmh, 0.5))
    assert min(r['n_points'] for r in out[1:]) >= es['min_points']


def test_vehicle_in_view_is_masked_out(setup):
    """A lead vehicle (moving with its own speed) covers part of the road: its corners are not used."""
    cfg, camera, cam, es = setup
    out, gt = _speeds(cfg, camera, cam, es, 25.0, lead=dict(z0=14.0, closing_mps=4.0, height_m=1.5, width_m=1.8))
    assert all(b is not None for b in gt['boxes'])
    assert out[-1]['speed_kmh'] == pytest.approx(90.0, rel=0.03)


def test_uncalibrated_camera_gives_nan_and_text(setup):
    cfg, camera, cam, es = setup
    out, _ = _speeds(cfg, camera, cam, es, 20.0, n=3, cam_for_speed=None)
    assert all(np.isnan(r['speed_kmh']) and r['n_points'] == 0 for r in out)
    assert ego_speed.speed_text(np.nan, calibrated=False) == 'speed n/a (uncalibrated camera)'
    assert ego_speed.speed_text(71.6) == '72 km/h' and ego_speed.speed_text(np.nan) == 'speed --'


def test_unreadable_frame_restarts_the_pair_and_smoothing_is_robust(setup):
    cfg, camera, cam, es = setup
    frames, _ = sr.render_clip(cfg, n_frames=6, speed_mps=15.0)
    st, out = ego_speed.speed_new(), []
    for k, f in enumerate(frames):
        st, r = ego_speed.speed_step(st, None if k == 3 else f, cam, [], camera, es, 20.0)
        out.append(r)
    assert np.isnan(out[3]['raw_kmh']) and np.isnan(out[4]['raw_kmh'])   # no pair across the gap
    assert out[5]['raw_kmh'] == pytest.approx(54.0, rel=0.02)
    assert out[5]['speed_kmh'] == pytest.approx(54.0, rel=0.02)


def test_shift_homography_and_settings(setup):
    cfg, camera, cam, es = setup
    assert np.allclose(ego_speed.shift_homography(camera, 0.0), np.eye(3))
    p = np.array([[640.0, 600.0]])
    q = ego_speed.distance.ground_points(p, camera)['forward_m'][0]
    from rsa import optical_flow
    p2 = optical_flow.apply_h(ego_speed.shift_homography(camera, 1.5), p)
    assert ego_speed.distance.ground_points(p2, camera)['forward_m'][0] == pytest.approx(q - 1.5, abs=1e-6)
    assert ego_speed.settings({}) is None and ego_speed.settings({'egospeed': {'enabled': False}}) is None
    s = ego_speed.settings({'egospeed': {'lk': {'win_size': 15}}})
    assert s['lk']['win_size'] == 15 and s['lk']['max_level'] == ego_speed.DEFAULTS['lk']['max_level']
