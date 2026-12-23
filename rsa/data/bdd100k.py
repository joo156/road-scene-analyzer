"""BDD100K detection labels and the object-crop prep (`main.py prep --which bdd`)."""
from __future__ import annotations

import json
import logging
import os
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from .common import SPLIT_NAMES, _image_seed, _pool, _run_jobs, save_npz
from .tags import difficulty_tag
from .splits import make_splits, write_splits
from .crops import KIND_BG, KIND_HARD_BG, KIND_POS, _object_crops_impl

log = logging.getLogger('rsa.data')   # one logger for the whole package, as before the split


# --------------------------------------------------------------------------------------
# BDD100K
# --------------------------------------------------------------------------------------

BDD_COLUMNS = ['image_id', 'x', 'y', 'width', 'height', 'label', 'weather', 'timeofday',
               'scene', 'occluded', 'truncated']


def _load_bdd_frames(labels_json: str) -> list[dict]:
    """det_20 json: a list of frames {name, attributes, labels?}. Missing file -> []."""
    if not os.path.isfile(labels_json):
        log.warning('BDD labels missing: %s', labels_json)
        return []
    with open(labels_json) as fh:
        return json.load(fh)


def _bdd_rows(frames: list[dict], keep) -> pd.DataFrame:
    """Flatten det_20 frames into one row per box (see read_bdd)."""
    keep = None if keep is None else set(keep)
    rows = []
    for fr in frames:
        a = fr.get('attributes') or {}
        for lab in fr.get('labels') or []:       # frames without objects have no 'labels' key
            cat, b = lab.get('category'), lab.get('box2d')
            if b is None or (keep is not None and cat not in keep):
                continue
            la = lab.get('attributes') or {}
            x1, y1, x2, y2 = (float(b[k]) for k in ('x1', 'y1', 'x2', 'y2'))
            rows.append({'image_id': fr['name'], 'x': x1, 'y': y1, 'width': x2 - x1,
                         'height': y2 - y1, 'label': cat, 'weather': a.get('weather', 'undefined'),
                         'timeofday': a.get('timeofday', 'undefined'),
                         'scene': a.get('scene', 'undefined'),
                         'occluded': bool(la.get('occluded', False)),
                         'truncated': bool(la.get('truncated', False))})
    return pd.DataFrame(rows, columns=BDD_COLUMNS)


def read_bdd(labels_json: str, keep=('car', 'bus', 'motorcycle')) -> pd.DataFrame:
    """Read a BDD100K det_20 label file into one row per box.

    Inputs: labels_json path; keep = categories to keep, or None for every category (needed when
    sampling background crops, which must avoid trucks, riders, signs and so on too).
    Output columns: image_id (frame name, e.g. 'b1c66a42-6f7d68ca.jpg'), x, y, width, height
    (image frame px, top-left corner), label, weather, timeofday, scene, occluded, truncated.
    Size filtering (object.min_short_side) is done in `object_crops`, which has the config.
    """
    return _bdd_rows(_load_bdd_frames(labels_json), keep)


def _bdd_job(job: dict) -> dict:
    """Worker: one BDD image -> object + background crops with per-crop tags."""
    try:
        img = cv2.imread(job['path'], cv2.IMREAD_COLOR)
        if img is None:
            return {'status': 'failed', 'reason': 'unreadable', 'image_id': job['image_id']}
        boxes = pd.DataFrame(job['boxes'])
        rng = np.random.default_rng(job['seed'])
        x, y, rows, kinds = _object_crops_impl(img, boxes, job['cfg'], rng)
        a = job['attrs']
        tags = [difficulty_tag('bdd', attrs={**a, 'occluded': bool(boxes.at[r, 'occluded'])
                                             if k == KIND_POS else False})
                for r, k in zip(rows, kinds)]
        return {'status': 'ok', 'image_id': job['image_id'], 'x': x, 'y': y, 'tag': tags,
                'kind': kinds}
    except Exception as e:  # noqa: BLE001  one bad image must not stop prep; reason is logged
        return {'status': 'failed', 'reason': f'error: {type(e).__name__}: {e}',
                'image_id': job['image_id']}


def prep_bdd(cfg: dict, workers: int | None = None) -> dict:
    """Build BDD100K splits, object crop caches and counts.

    Splits: official train -> train; the official val set is the pool for val and test, split
    50/50 by image name (GroupShuffleSplit with group = image_id; every BDD image comes from a
    different video, so an image is already a recording). The official BDD test set has no public
    labels, which is why val is split. Splits are written before any crop is cut.
    Crops: kept classes with short side >= object.min_short_side; cars are capped at
    object.car_cap per split (random, seeded) to limit imbalance, true counts are logged before the
    cap. Only images that contribute at least one positive crop are decoded; each gives up to
    object.hard_bg_per_image sign/light crops and object.background_per_image random crops
    (counted separately as background_hard / background_random).
    Writes splits/bdd_{split}.txt, cache/object_crops_{split}.npz (x, y, src, tag) and
    cache/object_counts.json. Returns the counts dict.
    """
    p = cfg['paths']
    cache, split_dir, seed = p['cache'], p['splits'], int(cfg['seed'])
    frames = {'train': _load_bdd_frames(p['bdd_labels']['train']),
              'val': _load_bdd_frames(p['bdd_labels']['val'])}
    pool = pd.DataFrame({'image_id': [f['name'] for f in frames['val']]})
    s = make_splits(pool, 'image_id', seed, fracs=(0.0, 0.5, 0.5))
    splits = {'train': sorted(f['name'] for f in frames['train']), 'val': s['val'], 'test': s['test']}
    write_splits(splits, split_dir, 'bdd')

    # image_id -> (official folder, frame attributes); all boxes of every category for background.
    where, attrs, box_parts = {}, {}, []
    for off in ('train', 'val'):
        for f in frames[off]:
            where[f['name']] = off
            attrs[f['name']] = {k: (f.get('attributes') or {}).get(k, 'undefined')
                                for k in ('weather', 'timeofday', 'scene')}
        box_parts.append(_bdd_rows(frames[off], keep=None))
    boxes = pd.concat(box_parts, ignore_index=True)
    rng = np.random.default_rng(seed)
    counts = {}
    with _pool(workers) as ex:
        for name in SPLIT_NAMES:
            counts[name] = _bdd_split(name, splits[name], boxes, where, attrs, cfg, rng, ex)
    with open(os.path.join(cache, 'object_counts.json'), 'w') as fh:
        json.dump(counts, fh, indent=2)
    return counts


def _bdd_split(name, split_ids, boxes, where, attrs, cfg, rng, ex) -> dict:
    """Crop one BDD split (positives after size filter and car cap, plus backgrounds), save it."""
    p, oc = cfg['paths'], cfg['object']
    classes, seed, cache = list(oc['classes']), int(cfg['seed']), p['cache']
    ids = set(split_ids)
    b = boxes[boxes['image_id'].isin(ids)].copy()
    kept = b['label'].isin(classes[1:])
    big = np.minimum(b['width'], b['height']) >= float(oc['min_short_side'])
    b['use'] = kept & big
    true_counts = b.loc[b['use'], 'label'].value_counts().to_dict()
    dropped_small = b.loc[kept & ~big, 'label'].value_counts().to_dict()
    car_rows = np.flatnonzero((b['use'] & (b['label'] == 'car')).to_numpy())
    cap = int(oc['car_cap'])
    if len(car_rows) > cap:
        drop = rng.choice(car_rows, len(car_rows) - cap, replace=False)
        b.iloc[drop, b.columns.get_loc('use')] = False
    img_ids = sorted(b.loc[b['use'], 'image_id'].unique())
    groups = dict(tuple(b.groupby('image_id')))
    jobs = [{'path': os.path.join(p['bdd_images'], where[i], i), 'image_id': i,
             'boxes': groups[i].reset_index(drop=True).to_dict('list'), 'attrs': attrs[i],
             'cfg': cfg, 'seed': _image_seed(seed, i)} for i in img_ids]
    res = _run_jobs(_bdd_job, jobs, ex)
    ok = [r for r in res if r['status'] == 'ok' and len(r['y'])]
    size = int(oc['crop'])
    x = np.concatenate([r['x'] for r in ok]) if ok else np.zeros((0, size, size, 3), np.uint8)
    y = np.concatenate([r['y'] for r in ok]) if ok else np.zeros(0, np.int64)
    src = np.concatenate([np.full(len(r['y']), r['image_id']) for r in ok]) if ok \
        else np.zeros(0, '<U1')
    tag = np.concatenate([np.asarray(r['tag'], str) for r in ok]) if ok else np.zeros(0, '<U1')
    save_npz(os.path.join(cache, f'object_crops_{name}.npz'), x=x, y=y, src=src, tag=tag)
    counts = {'n_images_in_split': len(ids), 'n_images_cropped': len(jobs),
              'n_failed': sum(r['status'] != 'ok' for r in res),
              'failed_reasons': dict(Counter(r['reason'] for r in res if r['status'] != 'ok')),
              'true_counts': {c: int(true_counts.get(c, 0)) for c in classes[1:]},
              'dropped_small': {c: int(dropped_small.get(c, 0)) for c in classes[1:]},
              'saved_counts': {c: int((y == k).sum()) for k, c in enumerate(classes)},
              'background_hard': int(sum((r['kind'] == KIND_HARD_BG).sum() for r in ok)),
              'background_random': int(sum((r['kind'] == KIND_BG).sum() for r in ok)),
              'tags': dict(Counter(tag.tolist()))}
    log.info('bdd %s: %s', name, counts)
    return counts
