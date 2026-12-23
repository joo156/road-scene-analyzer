"""rsa.mp4_faststart: move the MP4 index (moov atom) in front of the media data without re-encoding, so a browser
player starts on play. Clips are written here with cv2 exactly as rsa.video does (avc1, falling back to mp4v)."""
import os

import cv2
import numpy as np
import pytest

from rsa import mp4_faststart

WH = (160, 96)


def _write_clip(path, n=12, fps=10):
    """Small synthetic clip with a moving bar (distinct frames); avc1 when this OpenCV has an H.264 encoder."""
    vw = None
    for fc in ('avc1', 'mp4v'):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fc), fps, WH)
        if vw.isOpened():
            break
        vw.release()
        vw = None
    if vw is None:
        pytest.skip('no MP4 encoder in this OpenCV build')
    for i in range(n):
        img = np.full((WH[1], WH[0], 3), 40, np.uint8)
        cv2.rectangle(img, (8 * i, 20), (8 * i + 20, 70), (0, 200, 255), -1)
        vw.write(img)
    vw.release()
    return path


def _frames(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def test_cv2_clip_is_not_faststart_then_is(tmp_path):
    p = _write_clip(tmp_path / 'clip.mp4')
    assert not mp4_faststart.is_faststart(str(p))        # cv2 writes moov after mdat
    before = _frames(p)
    size = os.path.getsize(p)
    assert mp4_faststart.faststart(str(p)) is True
    assert mp4_faststart.is_faststart(str(p))
    assert os.path.getsize(p) == size                    # a remux: same atoms, only reordered
    after = _frames(p)
    assert len(after) == len(before) == 12
    assert all(np.array_equal(a, b) for a, b in zip(before, after))
    assert not os.path.exists(str(p) + '.faststart.tmp')


def test_second_call_returns_false_and_keeps_the_file(tmp_path):
    p = _write_clip(tmp_path / 'clip.mp4')
    assert mp4_faststart.faststart(str(p)) is True
    data = p.read_bytes()
    assert mp4_faststart.faststart(str(p)) is False
    assert p.read_bytes() == data


def test_file_without_moov_returns_false(tmp_path):
    p = tmp_path / 'no_moov.mp4'
    # ftyp + mdat only (well-formed atoms, no index)
    ftyp = (24).to_bytes(4, 'big') + b'ftypisom' + (512).to_bytes(4, 'big') + b'isomiso2'
    mdat = (16).to_bytes(4, 'big') + b'mdat' + b'\x00' * 8
    p.write_bytes(ftyp + mdat)
    assert mp4_faststart.is_faststart(str(p)) is False
    assert mp4_faststart.faststart(str(p)) is False
    assert p.read_bytes() == ftyp + mdat


# ---------------------------------------------------------------- rsa.video.run_video output (the GUI Video tab's video)

def _run_video(tmp_path, monkeypatch):
    import pandas as pd
    import yaml
    from rsa import video
    root = os.path.join(os.path.dirname(__file__), '..', '..')
    with open(os.path.join(root, 'configs', 'E7.yaml')) as f:
        cfg = yaml.safe_load(f)
    cfg['camera'] = os.path.join(root, cfg['camera'])
    src = tmp_path / 'clip'
    src.mkdir()
    for k in range(1, 4):
        img = np.full((720, 1280, 3), 90, np.uint8)
        cv2.line(img, (461, 420), (174, 715), (255, 255, 255), 14)
        cv2.line(img, (863, 420), (1180, 715), (255, 255, 255), 14)
        cv2.imwrite(str(src / f'{k}.jpg'), img)
    monkeypatch.setattr(video, 'propose', lambda *a, **k: pd.DataFrame(
        columns=['x', 'y', 'width', 'height', 'proposal_label', 'proposal_score']))
    score = lambda p: np.ones(len(p), np.float32)
    probs = lambda c: np.tile(np.array([[0.05, 0.9, 0.03, 0.02]], np.float32), (len(c), 1))
    out = tmp_path / 'annotated.mp4'
    s = video.run_video(cfg, str(src), str(out), propose_every=2, models_=(score, probs))
    return s, out


def test_run_video_writes_a_faststart_mp4(tmp_path, monkeypatch):
    s, out = _run_video(tmp_path, monkeypatch)
    assert s['n_frames'] == 3 and mp4_faststart.is_faststart(str(out))
    assert len(_frames(out)) == 3


def test_run_video_survives_a_faststart_failure(tmp_path, monkeypatch):
    def boom(path):
        raise ValueError('corrupt atom')
    monkeypatch.setattr(mp4_faststart, 'faststart', boom)
    s, out = _run_video(tmp_path, monkeypatch)
    assert s['n_frames'] == 3 and len(_frames(out)) == 3      # the video is still written, only not fast-start
