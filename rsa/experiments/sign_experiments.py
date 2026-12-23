"""E4: affine vs homography SIFT sign matching, on synthetic warps with exact ground truth and, when
annotations/sign_corners.json exists, on real photos."""
from __future__ import annotations

import json
import logging
import os

import cv2
import numpy as np
import pandas as pd

from rsa.experiments.common import list_images, load_refs

log = logging.getLogger('rsa')


def e4_backgrounds(cfg: dict) -> list[np.ndarray]:
    """Road backgrounds for synthetic sign warps: TuSimple test images, else the fallback folder."""
    eb = cfg.get('e4_backgrounds', {})
    n = int(eb.get('n', 20))
    paths = []
    try:
        from rsa import data
        ids = data.read_splits(cfg['paths']['splits'], 'tusimple')['test'][:n]
        paths = [os.path.join(cfg['paths']['tusimple_root'], i) for i in ids]
    except Exception as e:  # TuSimple not prepared yet: fall back, and say so
        log.warning('no TuSimple test split for E4 backgrounds (%s); using fallback folder', e)
    bgs = [b for b in (cv2.imread(p) for p in paths) if b is not None]
    if not bgs:
        bgs = [b for b in (cv2.imread(p) for p in list_images([eb.get('fallback_dir', 'samples')])[:n])
               if b is not None]
    if not bgs:
        raise SystemExit('E4 needs road background images (TuSimple test split or samples/)')
    return bgs


def run_e4(cfg: dict) -> dict:
    """E4: affine vs homography. Synthetic warps (mild vs strong, paired per trial, exact H) and,
    when annotations/sign_corners.json exists, real photos (success rate, normalized corner
    error, false positives). Success = matched AND corner error / true diagonal < sign.success_norm.
    """
    from rsa import evaluate, sign_matching
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    refs = load_refs(cfg, None)
    if not refs:
        raise SystemExit(f"no reference images in {cfg['paths']['refs']}")
    sc, bs = cfg['sign'], cfg['bootstrap']
    models_ = [a['model'] for a in cfg['arms']]
    df = sign_matching.run_e4(refs, e4_backgrounds(cfg), cfg, sc['e4']['n_per_ref'], cfg.get('seed', 0))
    df = df[df['model'].isin(models_)]
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, 'trials.csv'), index=False)
    summ = sign_matching.summarize_e4(df)
    # Paired CI in normalized units, so 'success' below is the same rule as sign_matching.summarize_e4.
    success_norm = float(sc.get('success_norm', 0.03))
    paired = evaluate.sign_paired_comparison(df.assign(corner_err=df['corner_err_norm']), 'affine', 'homography',
                                             success_px=success_norm, n_resamples=bs['n_resamples'],
                                             seed=cfg.get('seed', 0), confidence=bs['confidence'])
    ptab = pd.DataFrame([{'strength': k, **v['counts'],
                          **{f'err_norm_diff_{q}': v['err_diff'][q] for q in ('mean', 'low', 'high')},
                          **{f'success_diff_{q}': v['success_diff'][q] for q in ('mean', 'low', 'high')}}
                         for k, v in paired.items()])
    real, real_tab, fp_tab = run_e4_real(cfg, refs, models_, out_dir)
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'n_refs': len(refs),
               'success_norm': success_norm, 'synthetic': summ.to_dict('records'),
               'paired_homography_minus_affine': paired, 'real_photos': real}
    evaluate.write_metrics(out_dir, metrics, [
        ('Synthetic warps per strength and model (succ@t = matched and normalized corner error < t)', summ),
        ('Paired homography - affine on synthetic trials (normalized median error diff, success diff; 95% CI)', ptab),
        ('Real photos per model', real_tab), ('Real photos: false positives', fp_tab)])
    return metrics


def run_e4_real(cfg: dict, refs: list, models_: list, out_dir: str):
    """Real-photo part of E4 via sign_matching.run_real; skipped (and said so) without sign_corners.json."""
    from rsa import sign_matching
    corners = cfg['paths'].get('sign_corners', 'annotations/sign_corners.json')
    if not os.path.exists(corners):
        msg = f'skipped: no {corners}'
        return msg, msg, msg
    # Image paths in sign_corners.json are relative to its folder (annotations/).
    root = os.path.dirname(os.path.abspath(corners))
    # Negative scenes (no reference visible) only add false-positive opportunities.
    neg_path = cfg['paths'].get('sign_negatives', os.path.join(root, 'sign_negatives.json'))
    negatives = json.load(open(neg_path)) if os.path.exists(neg_path) else []
    rows, fps = zip(*(sign_matching.run_real(refs, corners, root, cfg, m, negatives=negatives) for m in models_))
    real, fp = pd.concat(rows, ignore_index=True), pd.concat(fps, ignore_index=True)
    real.to_csv(os.path.join(out_dir, 'real_trials.csv'), index=False)
    fp.to_csv(os.path.join(out_dir, 'real_false_positives.csv'), index=False)
    tab = sign_matching.summarize_e4(real, by=('model',))
    # FP opportunities: every (image, reference) pair that was not annotated.
    n_img = real.groupby('model')['image'].nunique() + len(negatives)
    n_ann = real.groupby('model').size()
    fp_tab = pd.DataFrame([{'model': m, 'n_false_pos': int((fp['model'] == m).sum()),
                            'n_opportunities': int(n_img.get(m, 0) * len(refs) - n_ann.get(m, 0))}
                           for m in models_])
    fp_tab['fp_rate'] = fp_tab['n_false_pos'] / fp_tab['n_opportunities'].replace(0, np.nan)
    return {'per_model': tab.to_dict('records'), 'false_positives': fp_tab.to_dict('records'),
            'corners': corners}, tab, fp_tab
