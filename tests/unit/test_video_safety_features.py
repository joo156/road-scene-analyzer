"""rsa.video with the new safety features end to end (FCW, ego-speed, event snapshots) and rsa.trip_report, on a
synthetic road clip with exact ground truth (tests/helpers/synthetic_road.py): the car drives at a known speed and a
lead vehicle in the ego lane closes in at a known speed. Stub models (no weights needed): an all-ones lane
scorer and a constant 'car' classifier; the proposer finds the rendered vehicle by colour."""
import os
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from rsa import distance, trip_report, video
from tests.helpers import synthetic_road as sr

ROOT = os.path.join(os.path.dirname(__file__), '..', '..')
FPS = 20.0
SPEED = 22.0                                  # m/s = 79.2 km/h
LEAD = dict(z0=30.0, closing_mps=9.0, height_m=1.5, width_m=1.8)


def _cfg(with_features=True):
    with open(os.path.join(ROOT, 'configs', 'E7.yaml')) as f:
        cfg = yaml.safe_load(f)
    with open(os.path.join(ROOT, 'configs', 'demo.yaml')) as f:
        demo = yaml.safe_load(f)
    cfg['camera'] = os.path.join(ROOT, cfg['camera'])
    cfg['distance'] = demo['distance']
    if with_features:
        for k in ('fcw', 'egospeed', 'report'):
            cfg[k] = demo[k]
    return cfg


def _fake_propose(img, vc, cam, probs_fn, classes, device):
    b, g, r = (img[:, :, k].astype(int) for k in range(3))
    ys, xs = np.nonzero((r > 120) & (g < 90) & (b < 90))
    if not len(xs):
        return pd.DataFrame(columns=['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score'])
    return pd.DataFrame({'x': [float(xs.min())], 'y': [float(ys.min())], 'width': [float(np.ptp(xs) + 1)],
                         'height': [float(np.ptp(ys) + 1)], 'proposal_label': ['car'], 'proposal_score': [0.9]})




@pytest.fixture(scope='module')
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('feat')
    cfg = _cfg()
    frames, gt = sr.render_clip(cfg, n_frames=40, fps=FPS, speed_mps=SPEED, lead=LEAD)
    d = tmp / 'clip'
    d.mkdir()
    import cv2
    for k, f in enumerate(frames, start=1):
        cv2.imwrite(str(d / f'{k}.png'), f)
    mp = pytest.MonkeyPatch()
    mp.setattr(video, 'propose', _fake_propose)
    try:
        cfg['video']['fps'] = FPS
        s = video.run_video(cfg, str(d), str(tmp / 'out.mp4'), propose_every=1,
                            models_=(lambda p: np.ones(len(p), np.float32),
                                     lambda c: np.tile(np.array([[0.05, 0.9, 0.03, 0.02]], np.float32), (len(c), 1))),
                            speed_camera=distance.build_camera(cfg), snapshots=True)
        s_off = video.run_video(_cfg(False), str(d), str(tmp / 'plain.mp4'), propose_every=1, max_frames=4,
                                write_video=False,
                                models_=(lambda p: np.ones(len(p), np.float32),
                                         lambda c: np.tile(np.array([[0.05, 0.9, 0.03, 0.02]], np.float32),
                                                           (len(c), 1))))
    finally:
        mp.undo()
    return s, s_off, gt, tmp


def test_frames_and_tracks_csv_columns(run):
    s, s_off, _, _ = run
    fr = pd.read_csv(s['frames_csv'])
    assert {'fcw_warning', 'fcw_min_ttc_s', 'fcw_track_id', 'speed_kmh', 'speed_kmh_raw', 'speed_points'} <= set(fr)
    tr = pd.read_csv(s['tracks_csv'])
    assert {'ttc_s', 'in_path'} <= set(tr) and 'det_box' not in tr
    plain = pd.read_csv(s_off['frames_csv'])                      # configs without the blocks: unchanged output
    assert not ({'fcw_warning', 'speed_kmh'} & set(plain)) and 'fcw' not in s_off and 'egospeed' not in s_off


def test_fcw_on_synthetic_closing_vehicle(run):
    s, _, gt, _ = run
    fr = pd.read_csv(s['frames_csv'])
    tr = pd.read_csv(s['tracks_csv'])
    ttc = tr.groupby('frame')['ttc_s'].min().reindex(fr['frame']).to_numpy()
    true = np.asarray(gt['ttc_s'])
    k = np.isfinite(ttc) & np.isfinite(true)
    assert k.sum() >= 25
    rel = np.abs(ttc[k] - true[k]) / true[k]
    assert np.median(rel) < 0.05 and rel.max() < 0.15             # detector box = rendered box, rounded to px
    f = s['fcw']
    assert f['episodes'] == 1 and f['frames_warning'] > 10
    first = f['episode_list'][0]['start_frame']
    assert true[first - 1] < f['threshold_s'] and true[first - 1] > f['threshold_s'] - 0.6
    assert f['min_ttc_s'] == pytest.approx(np.nanmin(true[k]), abs=0.2)


def test_speed_on_synthetic_road(run):
    s, _, _, _ = run
    e = s['egospeed']
    assert e['calibrated'] and e['frames_with_speed'] >= 35
    assert e['mean_kmh'] == pytest.approx(SPEED * 3.6, rel=0.03)
    assert e['min_kmh'] > SPEED * 3.6 * 0.9 and e['max_kmh'] < SPEED * 3.6 * 1.1


def test_snapshots_written_at_warning_start(run):
    s, _, _, _ = run
    snaps = s['snapshots']
    fc = [x for x in snaps if x['kind'] == 'fcw']
    assert len(fc) == 1 and fc[0]['frame'] == s['fcw']['episode_list'][0]['start_frame']
    assert all(os.path.exists(x['path']) for x in snaps)


def test_report_sections_numbers_and_no_external_urls(run):
    s, _, gt, tmp = run
    out = trip_report.build_report(s, str(tmp / 'trip_report.html'), {'clip': 'synthetic.mp4', 'camera': 'TuSimple camera',
                                                             'calibrated': True, 'source_wh': (1280, 720)})
    doc = open(out, encoding='utf-8').read()
    for section in ('Trip safety report', 'Clip', 'Speed and warnings over time', 'Events', 'Tracks per class',
                    'Collision warning', 'Not validated on real driving footage'):
        assert section in doc, section
    assert not re.search(r'(?:src|href)\s*=\s*["\']?(?:https?:)?//', doc) and 'http://' not in doc \
        and 'https://' not in doc and '@import' not in doc
    assert doc.count('data:image/png;base64,') == 1 and doc.count('data:image/jpeg;base64,') == len(s['snapshots'])
    assert f"{s['egospeed']['mean_kmh']:.0f}" in doc                 # numbers come from the run outputs
    assert f"{s['n_frames']} frames" in doc and f"min TTC {s['fcw']['episode_list'][0]['min_ttc_s']:.1f} s" in doc


def test_report_uncalibrated_and_empty(tmp_path):
    fr = pd.DataFrame({'frame': [1, 2, 3], 'warning': [0, 1, 0], 'offset_m': [0.1, 0.7, 0.2],
                       'speed_kmh': [np.nan] * 3, 'fcw_warning': [False] * 3, 'fcw_min_ttc_s': [np.nan] * 3,
                       'fcw_track_id': [np.nan] * 3})
    p = tmp_path / 'f.csv'
    fr.to_csv(p, index=False)
    s = {'frames_csv': str(p), 'fps': 20.0, 'n_frames': 3, 'ms_per_frame': 100.0, 'ms_per_frame_median': 90.0,
         'track_list': [{'label': 'car', 'n_obs': 3}, {'label': 'background', 'n_obs': 2}, {'label': 'bus', 'n_obs': 1}]}
    doc = open(trip_report.build_report(s, str(tmp_path / 'r.html'), {'calibrated': False}), encoding='utf-8').read()
    assert 'speed n/a (uncalibrated camera)' in doc and 'Lane departure right' in doc
    assert 'background (not a vehicle)' in doc and '>bus<' not in doc
    assert trip_report.class_counts(s) == {'car': 1, 'background': 1}
