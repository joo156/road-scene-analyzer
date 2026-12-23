"""Tests for rsa/box_proposals.py (automatic vehicle box proposals for the GUI)."""
import glob
import os

import cv2
import numpy as np
import pytest

from rsa import box_proposals as P

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_nms_hand_cases():
    boxes = [[0, 0, 10, 10],     # A, score 0.9
             [1, 1, 10, 10],     # B overlaps A with IoU 81/119 = 0.68
             [50, 50, 10, 10],   # C, disjoint
             [0, 0, 10, 20]]     # D contains A, IoU with A = 100/200 = 0.5
    scores = [0.9, 0.8, 0.7, 0.95]
    # iou 0.6: D (best) keeps A (IoU 0.5 not > 0.6); A suppresses B; C survives.
    assert list(P.nms(boxes, scores, 0.6)) == [3, 0, 2]
    # iou 0.45: D also suppresses A (0.5 > 0.45); B vs D IoU = 90/(100+200-90) = 0.43 so B survives
    # (A, which would have suppressed B, is already gone).
    assert list(P.nms(boxes, scores, 0.45)) == [3, 1, 2]
    # iou 0.4: D suppresses both A and B.
    assert list(P.nms(boxes, scores, 0.4)) == [3, 2]
    assert P.nms(np.zeros((0, 4)), [], 0.5).shape == (0,)


def test_window_grid_respects_horizon_and_bounds():
    win = P.window_grid((640, 360), horizon_y=200, sizes=(48, 96), stride_frac=0.5)
    assert len(win) > 0
    assert (win[:, 0] >= 0).all() and (win[:, 0] + win[:, 2] <= 640).all()
    assert (win[:, 1] + win[:, 3] <= 360).all()
    # every window bottom is below the horizon by a quarter of its size
    assert (win[:, 1] + win[:, 3] >= 200 + 0.25 * win[:, 3]).all()


def test_sliding_window_finds_planted_object_with_stub_classifier():
    img = np.full((360, 640, 3), 90, np.uint8)
    obj = (300, 250, 64, 64)  # x, y, w, h of a bright red square on a gray road
    cv2.rectangle(img, (obj[0], obj[1]), (obj[0] + obj[2] - 1, obj[1] + obj[3] - 1), (0, 0, 255), -1)

    def stub(crops):
        # "car" when the letterboxed crop is mostly red; score = red fraction. Background otherwise.
        red = ((crops[..., 2] > 200) & (crops[..., 1] < 50)).mean(axis=(1, 2))
        return np.where(red > 0.3, 1, 0), red.astype(np.float32)

    df = P.sliding_window_proposals(img, stub, cam=None, sizes=(48, 64, 96), stride_frac=0.25,
                                    score_thr=0.3, nms_iou=0.3, horizon_y=150)
    assert list(df.columns) == P.PROPOSAL_COLS
    assert len(df) >= 1
    best = df.iloc[0]
    assert best['proposal_label'] == 'car'
    cx, cy = best['x'] + best['width'] / 2, best['y'] + best['height'] / 2
    assert abs(cx - (obj[0] + 32)) <= 16 and abs(cy - (obj[1] + 32)) <= 16


def test_sliding_window_nothing_when_all_background():
    img = np.zeros((200, 300, 3), np.uint8)
    df = P.sliding_window_proposals(img, lambda c: (np.zeros(len(c), int), np.ones(len(c))), cam=None,
                                    sizes=(48,), horizon_y=50)
    assert len(df) == 0 and list(df.columns) == P.PROPOSAL_COLS


def _detector_weights_cached():
    import torch
    hub = os.path.join(torch.hub.get_dir(), 'checkpoints')
    return bool(glob.glob(os.path.join(hub, 'fasterrcnn_resnet50_fpn_v2_coco-*.pth')))


@pytest.mark.skipif(not _detector_weights_cached(), reason='COCO detector weights not in the torch cache (offline)')
def test_detector_proposals_columns_on_sample():
    path = os.path.join(ROOT, 'samples', 'road_01.jpg')
    if not os.path.exists(path):
        pytest.skip('samples/road_01.jpg missing')
    img = cv2.resize(cv2.imread(path), (1280, 720))
    df = P.detector_proposals(img, score_thr=0.4, min_side=16, device='cpu')
    assert list(df.columns) == P.PROPOSAL_COLS
    assert len(df) >= 1  # the sample shows several cars
    assert set(df['proposal_label']) <= set(P.DEFAULT_VEHICLES)
    assert (df['proposal_score'] >= 0.4).all()
    assert (df[['width', 'height']].min(axis=1) >= 16).all()
    assert (df['x'] >= 0).all() and (df['x'] + df['width'] <= 1280 + 1e-3).all()


class _FakeDetector:
    """Stands in for torchvision's Faster R-CNN: records its constructor kwargs and the inputs it sees."""

    def __init__(self, **kw):
        self.kw, self.seen = kw, []

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, images):
        import torch
        self.seen.append(tuple(images[0].shape))
        assert P._DET_LOCK.locked()                     # inference runs under the detector lock
        return [{'boxes': torch.tensor([[100.0, 300.0, 300.0, 420.0]]), 'labels': torch.tensor([3]),
                 'scores': torch.tensor([0.9])}]


def test_detector_cached_per_device_and_input_size(monkeypatch):
    """gui.detector_min_size reaches torchvision as min_size; each (device, size) is loaded once; None keeps the
    torchvision default (no min_size kwarg), which is what the experiments and the video path use."""
    import torchvision.models.detection as det
    made = []
    monkeypatch.setattr(det, 'fasterrcnn_resnet50_fpn_v2', lambda **kw: made.append(_FakeDetector(**kw)) or made[-1])
    monkeypatch.setattr(P, '_DET_CACHE', {})
    m512 = P.load_detector('cpu', 512)
    assert P.load_detector('cpu', 512.0) is m512 and m512.kw['min_size'] == 512
    m_def = P.load_detector('cpu')
    assert m_def is not m512 and 'min_size' not in m_def.kw and len(made) == 2
    assert all(m.kw['box_score_thresh'] == 0.05 for m in made)
    ms = P.warm_up_detector('cpu', 512)                 # one blank inference, no new model
    assert ms >= 0 and len(made) == 2 and m512.seen == [(3, 72, 128)]
    df = P.detector_proposals(np.zeros((720, 1280, 3), np.uint8), 0.4, 16, 'cpu', input_min_size=512)
    assert len(df) == 1 and df['proposal_label'].iloc[0] == 'car' and len(m512.seen) == 2
    assert not P._DET_LOCK.locked()


@pytest.mark.skipif(not _detector_weights_cached(), reason='COCO detector weights not in the torch cache (offline)')
def test_detector_input_size_512_on_real_photo():
    """The real detector at the GUI input size (512) still finds the cars of a busy real road photo
    (annotations/sign_scenes/neg_04.jpg, normalized like the GUI, whose cleaned proposals are 9 boxes at the
    default 800 and 10 at 512)."""
    from rsa.gui import helpers as gh
    img = gh.normalize_image(cv2.imread(os.path.join(ROOT, 'annotations', 'sign_scenes', 'neg_04.jpg')))
    P.warm_up_detector('cpu', 512)
    assert P.load_detector('cpu', 512).transform.min_size == (512,)
    df = P.detector_proposals(img, score_thr=0.4, min_side=16, device='cpu', input_min_size=512)
    assert list(df.columns) == P.PROPOSAL_COLS
    assert len(df) >= 5 and set(df['proposal_label']) <= set(P.DEFAULT_VEHICLES)
