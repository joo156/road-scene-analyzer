"""Difficulty tags (easy, shadow, night, faded, occluded) for TuSimple frames and BDD100K boxes.

TuSimple has no condition attributes, so its tags come from image statistics in the top view (heuristic
thresholds below, overridable per image with annotations/tags.csv); BDD100K tags come from its attributes.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import pandas as pd

from .crops import _tophat_bright


TAGS = ('easy', 'shadow', 'night', 'faded', 'occluded')

# Heuristic TuSimple tag thresholds (TuSimple has no condition attributes). Chosen by
# reasoning about typical daytime highway frames, not tuned on test data. Override per image
# with annotations/tags.csv when a manual tag is available.
NIGHT_MEDIAN_GRAY = 50        # median road brightness below this -> 'night'
SHADOW_REL = 0.6              # a road pixel darker than 0.6 x median road gray is "in shadow"
SHADOW_FRAC = 0.10            # more than 10% of the road in shadow -> 'shadow'
FADED_FRAC = 0.06             # fewer than 6% of label-band pixels bright by top-hat -> 'faded'. Calibrated by eye on real TuSimple: <0.05 were Botts-dots-only roads, 0.10-0.15 had clear dashed paint


# --------------------------------------------------------------------------------------
# Difficulty tags
# --------------------------------------------------------------------------------------

def load_tag_overrides(path: str = 'annotations/tags.csv') -> dict:
    """Manual tags from a CSV with columns image_id, tag. Missing file -> {}."""
    if not os.path.isfile(path):
        return {}
    df = pd.read_csv(path, dtype=str)
    df = df[df['tag'].isin(TAGS)]
    return dict(zip(df['image_id'], df['tag']))


def tag_stats(image, roi=None, label_mask=None, cfg=None) -> dict:
    """Image statistics behind the TuSimple tag HEURISTIC.

    Inputs: image BGR (prep passes the top view, so the road region is the whole frame), roi uint8
    mask of pixels to consider (None = all), label_mask (same frame, 0/255) or None, cfg for the
    top-hat parameters (None = ksize 15, thresh 20).
    Output: {'median_gray', 'dark_frac' (share of ROI darker than SHADOW_REL x median),
    'marking_frac' (share of label pixels that are top-hat bright; nan without labels)}.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    roi_b = np.ones(gray.shape, bool) if roi is None else roi > 0
    vals = gray[roi_b]
    if vals.size == 0:
        return {'median_gray': np.nan, 'dark_frac': np.nan, 'marking_frac': np.nan}
    med = float(np.median(vals))
    dark = float(np.mean(vals < SHADOW_REL * med))
    mfrac = np.nan
    if label_mask is not None and (label_mask > 0).any():
        c = cfg or {'lane': {'tophat': {'ksize': 15, 'thresh': 20}}}
        bright = _tophat_bright(gray, c)
        lab = (label_mask > 0) & roi_b
        mfrac = float(bright[lab].mean()) if lab.any() else np.nan
    return {'median_gray': med, 'dark_frac': dark, 'marking_frac': mfrac}


def difficulty_tag(source: str, attrs: dict | None = None, stats: dict | None = None,
                   image_id: str | None = None, overrides: dict | None = None) -> str:
    """One difficulty tag in ('easy', 'shadow', 'night', 'faded', 'occluded').

    A manual tag in `overrides` (image_id -> tag, see load_tag_overrides) always wins.
    source='bdd': attrs = {'timeofday', 'weather', 'occluded'} from the det_20 labels.
      night -> 'night'; else occluded box -> 'occluded'; else 'easy'. BDD weather has no tag in
      the fixed vocabulary, so it is not used for the tag (it stays available in the data).
    source='tusimple': HEURISTIC from `tag_stats` (TuSimple has no condition attributes), checked in
      order: median road gray < NIGHT_MEDIAN_GRAY -> 'night'; dark_frac > SHADOW_FRAC -> 'shadow';
      marking_frac < FADED_FRAC -> 'faded'; else 'easy'. These are image statistics, not
      annotations: report them as heuristic tags and spot-check a sample by eye.
    """
    if overrides and image_id in overrides:
        return overrides[image_id]
    if source == 'bdd':
        a = attrs or {}
        if a.get('timeofday') == 'night':
            return 'night'
        if bool(a.get('occluded', False)):
            return 'occluded'
        return 'easy'
    s = stats or {}
    if np.isfinite(s.get('median_gray', np.nan)) and s['median_gray'] < NIGHT_MEDIAN_GRAY:
        return 'night'
    if np.isfinite(s.get('dark_frac', np.nan)) and s['dark_frac'] > SHADOW_FRAC:
        return 'shadow'
    if np.isfinite(s.get('marking_frac', np.nan)) and s['marking_frac'] < FADED_FRAC:
        return 'faded'
    return 'easy'
