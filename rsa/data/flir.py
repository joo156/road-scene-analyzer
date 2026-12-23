"""Teledyne FLIR ADAS v2 thermal frames (E13): COCO reading, video-grouped splits and the thermal crop prep
(`main.py prep --which flir`).
"""
from __future__ import annotations

import json
import logging
import os
import re
import zlib
from collections import Counter

import cv2
import numpy as np
import pandas as pd

from .common import _image_seed, _pool, _run_jobs, save_npz
from .splits import make_splits, write_splits
from .crops import KIND_BG, KIND_HARD_BG, _object_crops_impl

log = logging.getLogger('rsa.data')   # one logger for the whole package, as before the split


# --------------------------------------------------------------------------------------
# Teledyne FLIR ADAS v2 (thermal), E13
# --------------------------------------------------------------------------------------
# On-disk layout of the official v2 release (kept by the Kaggle mirror samdazel/teledyne-flir-adas-thermal-dataset-v2
# under FLIR_ADAS_v2/):
#   <paths.flir>/images_thermal_train/{coco.json, index.json, data/*.jpg, analyticsData/*.tiff}
#   <paths.flir>/images_thermal_val/...   <paths.flir>/video_thermal_test/...
# data/ holds 8-bit AGC JPEGs (640x512); analyticsData/ the 16-bit raw frames (not used).
# File names are 'data/video-<video_id>-frame-<frame>-<uid>.jpg' and coco images carry extra_info.video_id
# (checked on the real val and test coco.json, 2026-12-23). The image folders' extra_info also has sparse
# 'hours' (day / night), 'scene' and 'weather' keys; the video test folder has only video_id.
# The README states that train, val and the test videos come from independent video sequences, and
# the real file list shows 133 / 17 / 8 videos with no shared id; prep_flir checks it again.

FLIR_FOLDERS = {'train': 'images_thermal_train', 'val': 'images_thermal_val', 'test': 'video_thermal_test'}
# FLIR category name -> project label. Kept classes use the project's names; light / sign become the
# BDD hard-background names so _object_crops_impl treats them exactly as in the BDD prep. Every other
# category (motor, bus, truck, train, other vehicle, dog, ...) keeps its FLIR name: never a positive, but
# it still blocks background sampling, so a background crop is never secretly a vehicle or a person.
FLIR_NAME_MAP = {'person': 'person', 'bike': 'bicycle', 'car': 'car', 'light': 'traffic light',
                 'sign': 'traffic sign'}
FLIR_VIDEO_RE = re.compile(r'video-([A-Za-z0-9]+)-frame-(\d+)')
DAYNIGHT_KEYS = ('hours', 'timeofday', 'time_of_day', 'daynight', 'day_night', 'lighting', 'tod')
FLIR_SPLITS = ('train', 'val', 'test', 'test_images')


def flir_video_frame(file_name: str, extra_info: dict | None = None) -> tuple[str, int]:
    """(video_id, frame index) of one FLIR image. extra_info.video_id wins over the name; a name without
    the 'video-<id>-frame-<n>' pattern becomes its own group (stem, -1): never merged with another frame."""
    m = FLIR_VIDEO_RE.search(os.path.basename(str(file_name)))
    vid = (extra_info or {}).get('video_id') if isinstance(extra_info, dict) else None
    if m:
        return str(vid or m.group(1)), int(m.group(2))
    return str(vid or os.path.splitext(os.path.basename(str(file_name)))[0]), -1


def daynight_value(obj) -> str | None:
    """'day' / 'night' found in a metadata dict or tag list, else None.

    Looks at keys named like a time-of-day field (DAYNIGHT_KEYS; FLIR v2 image extra_info uses 'hours')
    and at list/tuple tags such as index.json videos[].tags = ['night', 'city']; one nested level is
    searched. Anything else (dusk, unknown, missing, contradictory tags) is None: the breakdown then
    says 'unknown', it never guesses.
    """
    def norm(v):
        v = str(v).strip().lower()
        return v if v in ('day', 'night') else None

    if isinstance(obj, (list, tuple)):
        found = {norm(v) for v in obj if isinstance(v, str)} - {None}
        return found.pop() if len(found) == 1 else None
    if not isinstance(obj, dict):
        return None
    for k, v in obj.items():
        if str(k).lower() in DAYNIGHT_KEYS and isinstance(v, str) and norm(v):
            return norm(v)
    for k in ('tags', 'attributes', 'frameAttributes', 'videoAttributes', 'extra_info'):
        if k in obj:
            got = daynight_value(obj[k])
            if got:
                return got
    return None


def flir_daynight_from_index(index_path: str) -> dict:
    """Best-effort day/night per video from a Conservator index.json -> {video_id: 'day'|'night'}.

    Public readers of FLIR v2 use index.json['videos'][i] = {'id', 'tags', ...} and
    index.json['frames'][i]['videoMetadata'] = {'videoId', 'frameIndex'}; the attribute names are not
    documented, so only explicit 'day'/'night' values count (daynight_value). A video whose frames
    disagree is left out. Missing / unreadable file -> {}.
    """
    if not index_path or not os.path.isfile(index_path):
        return {}
    try:
        with open(index_path) as fh:
            d = json.load(fh)
    except (OSError, ValueError) as e:
        log.warning('index.json unreadable (%s): %s', index_path, e)
        return {}
    out = {}
    for v in (d.get('videos') or []) if isinstance(d, dict) else []:
        if isinstance(v, dict) and v.get('id') is not None:
            got = daynight_value(v)
            if got:
                out[str(v['id'])] = got
    votes: dict = {}
    for fr in (d.get('frames') or []) if isinstance(d, dict) else []:
        if not isinstance(fr, dict):
            continue
        vid = (fr.get('videoMetadata') or {}).get('videoId')
        got = daynight_value({k: v for k, v in fr.items() if k not in ('annotations', 'videoMetadata')})
        if vid is not None and got:
            votes.setdefault(str(vid), set()).add(got)
    for vid, st in votes.items():
        if len(st) == 1:
            out.setdefault(vid, next(iter(st)))
    return out


FLIR_IMAGE_COLUMNS = ['image_id', 'file_name', 'path', 'width', 'height', 'video_id', 'frame', 'daynight',
                      'daynight_source']
FLIR_BOX_COLUMNS = ['image_id', 'x', 'y', 'width', 'height', 'label', 'flir_label']


def read_flir_split(root: str, split_dir: str, name_map: dict | None = None,
                    daynight_index: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Read one FLIR v2 folder (coco.json) into an image table and a box table.

    Inputs: root = paths.flir (folder holding images_thermal_train etc.), split_dir (e.g.
    'images_thermal_val'), name_map FLIR category -> label (default FLIR_NAME_MAP; names not in it are
    kept as they are; mapping is by NAME because the coco ids differ from the README), daynight_index:
    also read index.json for day/night video tags.
    Day / night per frame, first hit wins: the frame's own extra_info ('hours'), then the video's frames
    when all tagged frames of that video agree (the tag is sparse but constant within a video), then
    index.json video tags, else 'unknown'. daynight_source says which.
    Outputs: images (FLIR_IMAGE_COLUMNS; image_id = '<split_dir>/<file_name>', unique across folders),
    boxes (FLIR_BOX_COLUMNS; COCO bbox [x, y, w, h], image px, top-left origin), info {status, n_images,
    n_boxes, n_videos, categories, extra_info_keys, daynight_sources}. A missing or broken coco.json gives
    empty tables and info.status = 'missing' / 'unreadable'.
    """
    name_map = FLIR_NAME_MAP if name_map is None else name_map
    coco_path = os.path.join(root, split_dir, 'coco.json')
    empty = (pd.DataFrame(columns=FLIR_IMAGE_COLUMNS), pd.DataFrame(columns=FLIR_BOX_COLUMNS))
    if not os.path.isfile(coco_path):
        log.warning('FLIR coco.json missing: %s', coco_path)
        return (*empty, {'status': 'missing', 'path': coco_path})
    try:
        with open(coco_path) as fh:
            coco = json.load(fh)
    except (OSError, ValueError) as e:
        log.warning('FLIR coco.json unreadable (%s): %s', coco_path, e)
        return (*empty, {'status': 'unreadable', 'path': coco_path})
    cats = {int(c['id']): str(c['name']) for c in coco.get('categories', [])}
    rows, extra_keys = [], Counter()
    for im in coco.get('images', []):
        fn = str(im['file_name'])
        extra = im.get('extra_info') if isinstance(im.get('extra_info'), dict) else {}
        extra_keys.update(extra.keys())
        vid, frame = flir_video_frame(fn, extra)
        rows.append({'coco_id': int(im['id']), 'image_id': f'{split_dir}/{fn}', 'file_name': fn,
                     'path': os.path.join(root, split_dir, fn), 'width': int(im.get('width', 640)),
                     'height': int(im.get('height', 512)), 'video_id': vid, 'frame': frame,
                     'daynight': daynight_value(extra)})
    images = pd.DataFrame(rows, columns=['coco_id'] + FLIR_IMAGE_COLUMNS)
    src = np.where(images['daynight'].notna(), 'frame', None)
    per_video = {v: set(g.dropna()) for v, g in images.groupby('video_id')['daynight']}
    vid_tag = {v: next(iter(t)) for v, t in per_video.items() if len(t) == 1}
    idx_tag = flir_daynight_from_index(os.path.join(root, split_dir, 'index.json')) if daynight_index else {}
    dn, ds = [], []
    for d0, s0, v in zip(images['daynight'], src, images['video_id']):
        if s0:
            dn.append(d0)
            ds.append('frame')
        elif v in vid_tag:
            dn.append(vid_tag[v])
            ds.append('video')
        elif v in idx_tag:
            dn.append(idx_tag[v])
            ds.append('index.json')
        else:
            dn.append('unknown')
            ds.append('none')
    images['daynight'], images['daynight_source'] = dn, ds
    by_coco = dict(zip(images['coco_id'], images['image_id']))
    brows, n_bad = [], 0
    for a in coco.get('annotations', []):
        try:
            x, y, w, h = (float(v) for v in a['bbox'])
            iid = by_coco[int(a['image_id'])]
            raw = cats.get(int(a['category_id']), str(a['category_id']))
        except (KeyError, TypeError, ValueError):
            n_bad += 1
            continue
        brows.append({'image_id': iid, 'x': x, 'y': y, 'width': w, 'height': h,
                      'label': name_map.get(raw, raw), 'flir_label': raw})
    boxes = pd.DataFrame(brows, columns=FLIR_BOX_COLUMNS)
    images = images.drop(columns='coco_id').drop_duplicates('image_id').reset_index(drop=True)
    info = {'status': 'ok', 'path': coco_path, 'split_dir': split_dir, 'n_images': int(len(images)),
            'n_boxes': int(len(boxes)), 'n_bad_annotations': n_bad, 'n_videos': int(images['video_id'].nunique()),
            'categories': sorted(set(cats.values())), 'extra_info_keys': dict(extra_keys),
            'daynight_sources': dict(Counter(ds))}
    return images, boxes, info


# Protection order for flir_check_groups: a video shared by two splits is removed from the LESS protected one.
FLIR_PROTECT = ('test', 'test_images', 'val', 'train')


def flir_check_groups(images: dict) -> dict:
    """Make the FLIR splits video-disjoint -> {'overlap': {'a&b': [video ids]}, 'removed': {split: n frames}}.

    images: {split: df with column video_id}. The official v2 folders share no video (real file list,
    2026-12-23), so normally nothing changes. If a video ever appears in two splits, its frames are
    removed from the less protected split (FLIR_PROTECT: test sets are never touched, then val, then
    train). Modifies the dict in place.
    """
    names = [n for n in FLIR_PROTECT if n in images]
    vids = {k: set(images[k]['video_id']) for k in names}
    overlap, removed = {}, {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sorted(vids[a] & vids[b])
            if common:
                overlap[f'{a}&{b}'] = common
    for i, split in enumerate(names):
        stronger = set().union(*(vids[n] for n in names[:i])) if i else set()
        bad = stronger & vids[split]
        if bad:
            keep = ~images[split]['video_id'].isin(bad)
            removed[split] = int((~keep).sum())
            images[split] = images[split][keep].reset_index(drop=True)
            vids[split] -= bad
            log.warning('FLIR: %d %s frames share a video with a more protected split; removed', removed[split], split)
    return {'overlap': overlap, 'removed': removed}


def flir_make_splits(images: dict, cfg: dict) -> tuple[dict, dict]:
    """Official FLIR folders -> project splits (frames tables), grouped by video. Returns (splits, info).

    flir.val_source:
      'train_videos' (default): val = flir.val_frac of the images_thermal_train VIDEOS (GroupShuffleSplit,
        seed cfg.seed), train = the other train videos, test = video_thermal_test (8 continuous videos, the
        official test), test_images = images_thermal_val as a second held-out test set. Why: the video test
        has almost no bicycles (113 boxes, 32 with short side >= 24, all in one video), so a second test
        set from 17 other videos is needed to say anything about the bicycle class.
      'official': val = images_thermal_val, test = video_thermal_test, no test_images.
    Then flir_check_groups removes any video shared by two splits from the less protected one.
    """
    fc = cfg.get('flir', {})
    mode = fc.get('val_source', 'train_videos')
    if mode == 'official':
        splits = {'train': images['train'], 'val': images['val'], 'test': images['test']}
    elif mode == 'train_videos':
        tr = images['train']
        s = make_splits(tr, 'video_id', int(cfg['seed']),
                        fracs=(1.0 - float(fc.get('val_frac', 0.1)), float(fc.get('val_frac', 0.1)), 0.0))
        val_ids = set(s['val'])
        splits = {'train': tr[~tr['image_id'].isin(val_ids)].reset_index(drop=True),
                  'val': tr[tr['image_id'].isin(val_ids)].reset_index(drop=True),
                  'test': images['test'], 'test_images': images['val']}
    else:
        raise ValueError(f'unknown flir.val_source {mode!r}')
    check = flir_check_groups(splits)
    return splits, {'val_source': mode, 'group_check': check,
                    'videos': {k: int(v['video_id'].nunique()) for k, v in splits.items()},
                    'frames': {k: int(len(v)) for k, v in splits.items()}}


def apply_class_cap(boxes: pd.DataFrame, caps: dict, seed: int, split: str) -> dict:
    """Randomly mark boxes of capped classes as unused (boxes['use'] = False) beyond caps[label].

    boxes must have bool 'use' (positives that passed the size filter). Same idea as the BDD car cap,
    for several classes; the RNG is seeded per (split, class) so one cap never shifts another.
    Returns {label: n dropped}. Modifies boxes in place.
    """
    dropped = {}
    for label, cap in (caps or {}).items():
        rows = np.flatnonzero((boxes['use'] & (boxes['label'] == label)).to_numpy())
        if cap is None or len(rows) <= int(cap):
            dropped[label] = 0
            continue
        rng = np.random.default_rng([int(seed), zlib.crc32(f'{split}/{label}'.encode())])
        drop = rng.choice(rows, len(rows) - int(cap), replace=False)
        boxes.iloc[drop, boxes.columns.get_loc('use')] = False
        dropped[label] = int(len(drop))
    return dropped


def read_thermal_bgr(path: str):
    """8-bit thermal frame -> BGR uint8 (H, W, 3) with three identical channels, or None if unreadable.
    IMREAD_GRAYSCALE also collapses a JPEG saved with 3 channels, so every frame enters the crops the
    same way; replicating gray to 3 channels keeps ObjectCNN (3 input channels) unchanged."""
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return None if g is None else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def _flir_job(job: dict) -> dict:
    """Worker: one FLIR thermal frame -> object + background crops (same rules as the BDD prep)."""
    try:
        img = read_thermal_bgr(job['path'])
        if img is None:
            return {'status': 'failed', 'reason': 'unreadable', 'image_id': job['image_id']}
        boxes = pd.DataFrame(job['boxes'])
        rng = np.random.default_rng(job['seed'])
        x, y, _, kinds = _object_crops_impl(img, boxes, job['cfg'], rng)
        return {'status': 'ok', 'image_id': job['image_id'], 'x': x, 'y': y, 'kind': kinds}
    except Exception as e:  # noqa: BLE001  one bad frame must not stop prep; reason is counted
        return {'status': 'failed', 'reason': f'error: {type(e).__name__}: {e}', 'image_id': job['image_id']}


def prep_flir(cfg: dict, workers: int | None = None) -> dict:
    """Build the FLIR ADAS v2 thermal splits, object crop caches and counts (E13).

    Splits: flir_make_splits (default: train / val from the images_thermal_train videos, test =
    video_thermal_test, test_images = images_thermal_val), all video-disjoint and written before any crop.
    Crops: as prep_bdd: classes object.classes[1:] with short side >= object.min_short_side, letterboxed
    64x64 with object.pad (data.letterbox_crop); per-class caps object.class_cap per split (seeded);
    only frames with at least one kept positive are decoded, each adds up to object.hard_bg_per_image
    light / sign crops and object.background_per_image random crops away from every other box.
    Thermal JPEGs are gray: replicated to 3 channels (read_thermal_bgr).
    Writes splits/flir_{split}.txt, cache/thermal_crops_{split}.npz (x, y, src, tag = day/night/unknown,
    video, kind) and cache/thermal_counts.json. Returns the counts dict.
    """
    p, oc, fc = cfg['paths'], cfg['object'], cfg.get('flir', {})
    root, cache, split_dir = p['flir'], p['cache'], p['splits']
    folders = {**FLIR_FOLDERS, **(fc.get('folders') or {})}
    name_map = {**FLIR_NAME_MAP, **(fc.get('name_map') or {})}
    dn_folders = set(fc.get('daynight_index_folders', list(FLIR_FOLDERS)))
    data_name = fc.get('data', 'thermal_crops')
    images, boxes, infos = {}, [], {}
    for name, folder in folders.items():
        images[name], b, infos[name] = read_flir_split(root, folder, name_map, name in dn_folders)
        boxes.append(b)
        log.info('flir %s (%s): %s', name, folder, {k: v for k, v in infos[name].items() if k != 'categories'})
    if any(infos[n]['status'] != 'ok' for n in folders):
        raise SystemExit(f"FLIR annotations not found or unreadable under {root}: "
                         f"{ {n: infos[n]['status'] for n in folders} }; set paths.flir to the folder that "
                         'holds images_thermal_train/, images_thermal_val/ and video_thermal_test/')
    splits, split_info = flir_make_splits(images, cfg)
    write_splits({n: sorted(df['image_id']) for n, df in splits.items()}, split_dir, 'flir')
    boxes = pd.concat(boxes, ignore_index=True)
    counts = {'root': root, 'folders': folders, 'classes': list(oc['classes']), **split_info,
              'folder_info': {n: {k: v for k, v in i.items() if k != 'path'} for n, i in infos.items()}}
    with _pool(workers) as ex:
        for name, df in splits.items():
            counts[name] = _flir_split(name, df, boxes, cfg, ex, data_name)
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(cache, 'thermal_counts.json'), 'w') as fh:
        json.dump(counts, fh, indent=2)
    return counts


def _flir_split(name, imgs, boxes, cfg, ex, data_name) -> dict:
    """Crop one FLIR split and save cache/<data_name>_<name>.npz; returns its counts."""
    p, oc = cfg['paths'], cfg['object']
    classes, seed, size = list(oc['classes']), int(cfg['seed']), int(oc['crop'])
    ids = set(imgs['image_id'])
    b = boxes[boxes['image_id'].isin(ids)].copy().reset_index(drop=True)
    kept = b['label'].isin(classes[1:])
    big = np.minimum(b['width'], b['height']) >= float(oc['min_short_side'])
    b['use'] = kept & big
    true_counts = b.loc[b['use'], 'label'].value_counts().to_dict()
    dropped_small = b.loc[kept & ~big, 'label'].value_counts().to_dict()
    capped = apply_class_cap(b, oc.get('class_cap') or {}, seed, name)
    meta = imgs.set_index('image_id')
    img_ids = sorted(b.loc[b['use'], 'image_id'].unique())
    grouped = dict(tuple(b.groupby('image_id')))
    jobs = [{'path': meta.at[i, 'path'], 'image_id': i,
             'boxes': grouped[i].drop(columns='flir_label').reset_index(drop=True).to_dict('list'),
             'cfg': cfg, 'seed': _image_seed(seed, i)} for i in img_ids]
    res = _run_jobs(_flir_job, jobs, ex)
    ok = [r for r in res if r['status'] == 'ok' and len(r['y'])]
    x = np.concatenate([r['x'] for r in ok]) if ok else np.zeros((0, size, size, 3), np.uint8)
    y = np.concatenate([r['y'] for r in ok]).astype(np.int64) if ok else np.zeros(0, np.int64)
    kind = np.concatenate([r['kind'] for r in ok]).astype(np.int64) if ok else np.zeros(0, np.int64)

    def per_crop(col):
        if not ok:
            return np.zeros(0, '<U1')
        return np.concatenate([np.full(len(r['y']), str(meta.at[r['image_id'], col]) if col else r['image_id'])
                               for r in ok]).astype(str)

    src, tag, video = per_crop(None), per_crop('daynight'), per_crop('video_id')
    save_npz(os.path.join(p['cache'], f'{data_name}_{name}.npz'), x=x, y=y, src=src, tag=tag, video=video,
             kind=kind)
    folders = sorted({i.split('/')[0] for i in ids})
    counts = {'folders': folders, 'n_images_in_split': int(len(ids)),
              'n_videos': int(imgs['video_id'].nunique()) if len(imgs) else 0,
              'n_images_cropped': len(jobs), 'n_failed': sum(r['status'] != 'ok' for r in res),
              'failed_reasons': dict(Counter(r['reason'] for r in res if r['status'] != 'ok')),
              'flir_box_counts': {str(k): int(v) for k, v in b['flir_label'].value_counts().items()},
              'true_counts': {c: int(true_counts.get(c, 0)) for c in classes[1:]},
              'dropped_small': {c: int(dropped_small.get(c, 0)) for c in classes[1:]},
              'dropped_by_cap': capped,
              'saved_counts': {c: int((y == k).sum()) for k, c in enumerate(classes)},
              'background_hard': int((kind == KIND_HARD_BG).sum()),
              'background_random': int((kind == KIND_BG).sum()),
              'daynight_images': {str(k): int(v) for k, v in imgs['daynight'].value_counts().items()},
              'daynight_sources': {str(k): int(v) for k, v in imgs['daynight_source'].value_counts().items()},
              'daynight_crops': dict(Counter(tag.tolist())),
              'videos_with_class': {c: int(len(set(video[y == k].tolist()))) for k, c in enumerate(classes)}}
    log.info('flir %s: %s', name, {k: counts[k] for k in ('n_images_in_split', 'n_videos', 'saved_counts')})
    return counts
