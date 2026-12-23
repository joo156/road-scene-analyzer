"""TuSimple lane detection: label reading, label geometry (ego lanes, ground truth at the eval rows) and the
lane-patch prep (`main.py prep --which tusimple`).

TuSimple writes x = -2 where a lane is not visible on a row; it is read as np.nan.
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import yaml

from .common import SPLIT_NAMES, _image_seed, _pool, _run_jobs, save_npz
from .tags import difficulty_tag, load_tag_overrides, tag_stats
from .splits import make_splits, tusimple_groups, write_splits
from .crops import _lane_patches_impl

log = logging.getLogger('rsa.data')   # one logger for the whole package, as before the split


TUSIMPLE_ABSENT = -2          # TuSimple writes x = -2 where a lane is not visible on that row
CLIP_FRAMES = 20              # TuSimple: 20 frames per clip at 20 fps, only frame 20 is labeled


# --------------------------------------------------------------------------------------
# TuSimple reading and label geometry
# --------------------------------------------------------------------------------------

def read_tusimple(root: str, label_files: list[str]) -> pd.DataFrame:
    """Read TuSimple json-lines label files into one row per labeled frame.

    Inputs: `root` dataset folder; `label_files` names relative to `root` (or absolute).
    Each line holds `raw_file` (e.g. 'clips/0313-1/6040/20.jpg'), `h_samples` (row y values,
    image frame) and `lanes` (one list of x per lane, -2 = absent).
    Output columns: image_id (raw_file, str), clip_id (parent folder of the frame, e.g.
    'clips/0313-1/6040'), drive_id ('clips/0313-1', coarser recording group), path (absolute
    image path), h_samples (list[int]), lanes (list[list[float]], np.nan where absent),
    label_file (name of the file the row came from).
    Image paths are resolved relative to the label file's folder first (the official layout
    puts each label file next to its `clips/` folder), then relative to `root`.
    Missing label files and malformed lines are skipped and counted in `df.attrs`.
    """
    rows, n_bad, missing = [], 0, []
    for lf in label_files:
        lpath = lf if os.path.isabs(lf) else os.path.join(root, lf)
        if not os.path.isfile(lpath):
            missing.append(lf)
            log.warning('TuSimple label file missing: %s', lpath)
            continue
        base = os.path.dirname(os.path.abspath(lpath))
        with open(lpath) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    raw = rec['raw_file']
                    hs = [int(v) for v in rec['h_samples']]
                    lanes = [[np.nan if v == TUSIMPLE_ABSENT else float(v) for v in lane]
                             for lane in rec['lanes']]
                    if any(len(lane) != len(hs) for lane in lanes):
                        raise ValueError('lane length != h_samples length')
                except (ValueError, KeyError, TypeError):
                    n_bad += 1
                    continue
                path = os.path.join(base, raw)
                if not os.path.exists(path):
                    path = os.path.join(root, raw)
                clip = os.path.dirname(raw)
                rows.append({'image_id': raw, 'clip_id': clip, 'drive_id': os.path.dirname(clip),
                             'path': os.path.abspath(path), 'h_samples': hs, 'lanes': lanes,
                             'label_file': os.path.basename(lf)})
    df = pd.DataFrame(rows, columns=['image_id', 'clip_id', 'drive_id', 'path', 'h_samples',
                                     'lanes', 'label_file'])
    # A frame labeled twice would leak across splits through its id; keep the first copy.
    df = df.drop_duplicates('image_id').reset_index(drop=True)
    df.attrs['n_bad_lines'] = n_bad
    df.attrs['missing_label_files'] = missing
    return df


def clip_frame_paths(path: str, n: int = CLIP_FRAMES) -> list[str]:
    """Frames 1..n of the clip that holds the labeled frame `path` (clips/<date>/<clip>/20.jpg), in time order.
    Works for absolute paths and for image ids relative to the TuSimple root."""
    d = os.path.dirname(path)
    return [os.path.join(d, f'{k}.jpg') for k in range(1, n + 1)]


def _valid_runs(xs: np.ndarray) -> list[np.ndarray]:
    """Index arrays of consecutive non-nan samples (a lane is broken wherever x is nan)."""
    idx = np.flatnonzero(np.isfinite(xs))
    if idx.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return np.split(idx, cuts)


def rasterize_lanes(lanes, h_samples, shape_hw, thickness=10) -> np.ndarray:
    """Draw labeled lanes as a binary mask in the image frame.

    Inputs: `lanes` list of x lists (nan = absent), `h_samples` row y values, `shape_hw` (H, W).
    Output: uint8 mask (H, W) with 0/255. Each lane is drawn with `cv2.polylines` as separate
    polylines for every run of consecutive labeled samples, so a nan gap is never bridged by a
    straight segment that the annotator did not draw. Single isolated samples are skipped
    (no direction, so no line). LINE_8 keeps the mask strictly binary (LINE_AA would not).
    """
    mask = np.zeros(tuple(shape_hw[:2]), np.uint8)
    ys = np.asarray(h_samples, np.float64)
    polys = []
    for lane in lanes:
        xs = np.asarray(lane, np.float64)
        for run in _valid_runs(xs):
            if run.size >= 2:
                polys.append(np.round(np.stack([xs[run], ys[run]], 1)).astype(np.int32))
    if polys:
        cv2.polylines(mask, polys, isClosed=False, color=255, thickness=int(thickness),
                      lineType=cv2.LINE_8)
    return mask


def ego_lanes(lanes, h_samples, img_w) -> tuple[int | None, int | None]:
    """Pick the ego lane boundaries: nearest labeled lane on each side of the image center.

    Inputs: lanes (nan = absent), h_samples (image rows), img_w (pixels).
    Output: (left_index, right_index) into `lanes`, None when a side has no lane.
    Each lane's x is taken at the bottom-most labeled row of the frame (y_ref). A lane whose
    labels stop above y_ref is extended with a line through its lowest (up to 5) samples: this is
    only used to decide which side of center a lane is on, never as ground truth. Without it an
    ego lane that is labeled only to y=600 would be compared at a different depth than its
    neighbour and could be mis-sorted.
    """
    ys = np.asarray(h_samples, np.float64)
    xs_all = [np.asarray(lane, np.float64) for lane in lanes]
    valid_rows = [ys[np.isfinite(xs)] for xs in xs_all]
    if not any(v.size for v in valid_rows):
        return None, None
    y_ref = max(v.max() for v in valid_rows if v.size)
    center = img_w / 2.0
    best_left, best_right = (None, -np.inf), (None, np.inf)
    for i, xs in enumerate(xs_all):
        ok = np.isfinite(xs)
        if not ok.any():
            continue
        y_v, x_v = ys[ok], xs[ok]
        order = np.argsort(y_v)[::-1][:5]            # lowest (nearest) samples first
        if order.size >= 2 and np.ptp(y_v[order]) > 0:
            a, b = np.polyfit(y_v[order], x_v[order], 1)
            x_ref = a * y_ref + b
        else:
            x_ref = x_v[order[0]]
        if x_ref < center and x_ref > best_left[1]:
            best_left = (i, x_ref)
        elif x_ref >= center and x_ref < best_right[1]:
            best_right = (i, x_ref)
    return best_left[0], best_right[0]


def _lane_x_at(xs: np.ndarray, ys: np.ndarray, y: float) -> float:
    """x of one labeled lane at row y, interpolated only between two adjacent labeled samples.

    Returns nan if y is outside the labeled range or either neighbouring sample is unlabeled,
    so the ground truth never invents lane positions the annotator did not give.
    """
    j = np.searchsorted(ys, y)
    if j < len(ys) and ys[j] == y:
        return float(xs[j])
    if j == 0 or j >= len(ys):
        return np.nan
    x0, x1 = xs[j - 1], xs[j]
    if not (np.isfinite(x0) and np.isfinite(x1)):
        return np.nan
    t = (y - ys[j - 1]) / (ys[j] - ys[j - 1])
    return float(x0 + t * (x1 - x0))


def ego_ground_truth(lanes, h_samples, img_w, eval_rows) -> dict:
    """Ego lane ground truth at the evaluation rows.

    Inputs: lanes, h_samples (image frame), img_w, eval_rows (image y values).
    Output: {'left': (len(eval_rows),) float array, 'right': ...} with x in original image px,
    nan where that lane is unlabeled (or the side has no lane). Interpolation is linear between
    adjacent labeled samples only, never extrapolated.
    """
    ys = np.asarray(h_samples, np.float64)
    order = np.argsort(ys)
    ys = ys[order]
    left, right = ego_lanes(lanes, h_samples, img_w)
    out = {}
    for side, idx in (('left', left), ('right', right)):
        vals = np.full(len(eval_rows), np.nan)
        if idx is not None:
            xs = np.asarray(lanes[idx], np.float64)[order]
            vals = np.array([_lane_x_at(xs, ys, float(y)) for y in eval_rows])
        out[side] = vals
    return out


def _load_camera_h(path: str):
    """H_road and topview_wh from the camera yaml (same math as rsa.lanes.road_homography)."""
    with open(path) as fh:
        cam = yaml.safe_load(fh)
    H = cv2.getPerspectiveTransform(np.float32(cam['src']), np.float32(cam['dst']))
    return H.astype(np.float64), tuple(int(v) for v in cam['topview_wh']), cam


def _tusimple_job(job: dict) -> dict:
    """Worker: one TuSimple frame -> patches + tag stats, or a failure status."""
    try:
        img = cv2.imread(job['path'], cv2.IMREAD_COLOR)
        if img is None:
            return {'status': 'failed', 'reason': 'unreadable', 'image_id': job['image_id']}
        if img.shape[:2] != tuple(job['image_hw']):
            # H_road was picked for 1280x720; another size would put patches in the wrong place.
            return {'status': 'failed', 'reason': 'size', 'image_id': job['image_id']}
        cfg = job['cfg']
        lab = rasterize_lanes(job['lanes'], job['h_samples'], img.shape[:2],
                              cfg['patches']['label_thickness'])
        rng = np.random.default_rng(job['seed'])
        x, y, hard, top = _lane_patches_impl(img, lab, job['H'], job['topview_wh'], cfg, rng)
        stats = tag_stats(top['top_img'], top['valid'], top['top_lab'], cfg)
        return {'status': 'ok', 'image_id': job['image_id'], 'x': x, 'y': y, 'hard': hard,
                'stats': stats, 'neg_ambiguous': top['neg_ambiguous']}
    except Exception as e:  # noqa: BLE001  one bad frame must not stop prep; reason is logged
        return {'status': 'failed', 'reason': f'error: {type(e).__name__}: {e}',
                'image_id': job['image_id']}


def prep_tusimple(cfg: dict, workers: int | None = None) -> dict:
    """Build TuSimple splits, lane patch caches, heuristic tags and counts.

    Splits: the official train label files are split into train/val by recording block
    (tusimple_groups: splits.block_size consecutive clips of one drive per group; GroupShuffleSplit,
    85/15 of blocks, seed cfg.seed); the official test labels stay the lane test
    set untouched, so lane results are comparable with the benchmark and no test clip is ever
    tuned on. Writes splits/tusimple_{train,val,test}.txt, cache/lane_patches_{split}.npz
    (x, y, src, hard), cache/tusimple_tags.csv (image_id, split, tag, tag_source, stats) and
    cache/lane_counts.json (true per-split counts incl. failures). Returns the counts dict.
    """
    p = cfg['paths']
    root, cache, split_dir = p['tusimple_root'], p['cache'], p['splits']
    seed = int(cfg['seed'])
    H, topview_wh, cam = _load_camera_h(cfg['camera'])
    image_hw = (int(cam.get('image_wh', [1280, 720])[1]), int(cam.get('image_wh', [1280, 720])[0]))

    df_tr = read_tusimple(root, p['tusimple_train_labels'])
    df_te = read_tusimple(root, p['tusimple_test_labels'])
    # Labeled frames whose image was never downloaded (e.g. a partial mirror) are NOT part of the
    # dataset: drop them before splitting, so they cannot appear as "failed inputs" in the test set.
    # This is different from an image that exists but cannot be decoded, which is a real failure.
    n_lab = {'train': len(df_tr), 'test': len(df_te)}
    df_tr = df_tr[df_tr['path'].map(os.path.exists)].reset_index(drop=True)
    df_te = df_te[df_te['path'].map(os.path.exists)].reset_index(drop=True)
    log.info('tusimple labeled frames with an image on disk: train %d/%d, test %d/%d',
             len(df_tr), n_lab['train'], len(df_te), n_lab['test'])
    # Splits are made on ids BEFORE any patch is cut, so no patch can cross a split boundary.
    df_tr['block_id'] = tusimple_groups(df_tr, cfg['splits']['block_size'])
    s = make_splits(df_tr, 'block_id', seed, fracs=(0.85, 0.15, 0.0))
    splits = {'train': s['train'], 'val': s['val'], 'test': sorted(df_te['image_id'].tolist())}
    write_splits(splits, split_dir, 'tusimple')

    df_all = pd.concat([df_tr, df_te], ignore_index=True).drop_duplicates('image_id')
    df_all = df_all.set_index('image_id')
    overrides = load_tag_overrides(os.path.join('annotations', 'tags.csv'))
    counts, tag_rows = {}, []
    with _pool(workers) as ex:
        for name in SPLIT_NAMES:
            ids = splits[name]
            jobs = [{'path': df_all.at[i, 'path'], 'image_id': i, 'lanes': df_all.at[i, 'lanes'],
                     'h_samples': df_all.at[i, 'h_samples'], 'H': H, 'topview_wh': topview_wh,
                     'image_hw': image_hw, 'cfg': cfg, 'seed': _image_seed(seed, i)} for i in ids]
            # Save each split as soon as it is done, so only one split's patches sit in memory.
            res = _run_jobs(_tusimple_job, jobs, ex)
            ok = [r for r in res if r['status'] == 'ok']
            xs = [r['x'] for r in ok]
            size = int(cfg['lane']['patch']['size'])
            x = np.concatenate(xs) if xs else np.zeros((0, size, size, 3), np.uint8)
            y = np.concatenate([r['y'] for r in ok]) if ok else np.zeros(0, np.int64)
            hard = np.concatenate([r['hard'] for r in ok]) if ok else np.zeros(0, np.uint8)
            src = np.concatenate([np.full(len(r['y']), r['image_id']) for r in ok]) if ok \
                else np.zeros(0, '<U1')
            save_npz(os.path.join(cache, f'lane_patches_{name}.npz'), x=x, y=y, src=src, hard=hard)
            tags = Counter()
            for r in ok:
                tag = difficulty_tag('tusimple', stats=r['stats'], image_id=r['image_id'],
                                     overrides=overrides)
                tags[tag] += 1
                tag_rows.append({'image_id': r['image_id'], 'split': name, 'tag': tag,
                                 'tag_source': 'manual' if r['image_id'] in overrides else 'heuristic',
                                 **r['stats']})
            counts[name] = {'n_images': len(ids), 'n_ok': len(ok), 'n_failed': len(res) - len(ok),
                            'failed_reasons': dict(Counter(r['reason'] for r in res
                                                           if r['status'] != 'ok')),
                            'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum()),
                            'n_hard': int(hard.sum()),
                            'neg_ambiguous_dropped': int(sum(r['neg_ambiguous'] for r in ok)),
                            'tags': dict(tags),
                            'n_clips': int(df_all.loc[ids, 'clip_id'].nunique()) if ids else 0}
            log.info('tusimple %s: %s', name, counts[name])
    counts['label_file_issues'] = {'bad_lines': int(df_tr.attrs['n_bad_lines'] +
                                                    df_te.attrs['n_bad_lines']),
                                   'missing': df_tr.attrs['missing_label_files'] +
                                   df_te.attrs['missing_label_files']}
    pd.DataFrame(tag_rows).to_csv(os.path.join(cache, 'tusimple_tags.csv'), index=False)
    with open(os.path.join(cache, 'lane_counts.json'), 'w') as fh:
        json.dump(counts, fh, indent=2)
    return counts
