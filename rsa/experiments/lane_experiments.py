"""Lane experiments on TuSimple: validation tuning (main.py tune), the preprocessing comparison (main.py
exp-preproc), E1 (classical vs CNN-filtered candidates), E1b / E1c (curved lanes, temporal tracking over the clip)
and E12 (Hough vs RANSAC line fitting).

The test split is used once: E1, E1b, E1c and E12 refuse to run on test unless the config holds the values tuned
on validation (check_tuned). Every number is written to runs/<name>/metrics.json and metrics.md.
"""
from __future__ import annotations

import json
import itertools
import logging
import os
import time

import cv2
import numpy as np
import pandas as pd
import yaml

from rsa.experiments.common import load_camera, train_if_missing
from rsa.pipeline import cfg_get, cfg_set

log = logging.getLogger('rsa')


# ---------------------------------------------------------------- lane evaluation helpers (E1, tune, preproc)

def lane_split(cfg: dict, split: str) -> tuple[pd.DataFrame, dict]:
    """Labeled TuSimple frames of one fixed split and their ego ground truth.

    Ground truth comes from the labels only (image width from the camera yaml image_wh), so an
    image that later fails to load still has a gt entry and is counted as invalid, not dropped.
    Returns (df sorted by image_id, gts {image_id: {'left','right'} x at eval rows}).
    """
    from rsa import data
    p = cfg['paths']
    ids = set(data.read_splits(p['splits'], 'tusimple')[split])
    df = data.read_tusimple(p['tusimple_root'], p['tusimple_train_labels'] + p['tusimple_test_labels'])
    df = df[df['image_id'].isin(ids)].sort_values('image_id').reset_index(drop=True)
    img_w = int(load_camera(cfg).get('image_wh', (1280, 720))[0])
    gts = {r.image_id: data.ego_ground_truth(r.lanes, r.h_samples, img_w, cfg['eval_rows'])
           for r in df.itertuples()}
    log.info('tusimple %s: %d labeled frames', split, len(df))
    return df, gts


def lane_pass(df: pd.DataFrame, prepare, arms: list) -> tuple[dict, dict, list]:
    """Run several lane arms on each image, reading and preparing the image once.

    prepare(row, img) -> state shared by all arms (e.g. top view, warped label).
    arms: list of (name, fn) with fn(state) -> dict with 'x_at_rows' and optionally
    'timings_ms' and 'extra' (a dict of per-image numbers, e.g. pixel counts).
    Failure is a value: an unreadable image, or an exception in prepare or in one arm, leaves
    no prediction for that image (in every arm, or in that arm). The gt-driven
    evaluate.lane_eval_table then counts it as invalid. Returns (preds, timings, extras).
    """
    preds = {n: {} for n, _ in arms}
    timings = {n: [] for n, _ in arms}
    extras = []
    for row in df.itertuples():
        img = cv2.imread(row.path, cv2.IMREAD_COLOR)
        if img is None:
            log.error('unreadable image %s: counted as invalid in every arm', row.path)
            continue
        try:
            state = prepare(row, img)
        except Exception:
            log.exception('prepare failed on %s: counted as invalid in every arm', row.image_id)
            continue
        for name, fn in arms:
            try:
                res = fn(state)
            except Exception:
                log.exception('arm %s failed on %s: counted as invalid in that arm', name, row.image_id)
                continue
            preds[name][row.image_id] = res['x_at_rows']
            timings[name].append(res.get('timings_ms') or {})
            if res.get('extra'):
                extras.append({'image_id': row.image_id, 'arm': name, **res['extra']})
    return preds, timings, extras


def warped_label(cfg, cam, H_road, row, img) -> np.ndarray:
    """TuSimple label lines rasterized in the image and warped to the top view (nearest)."""
    from rsa import data, lanes
    h, w = img.shape[:2]
    label = data.rasterize_lanes(row.lanes, row.h_samples, (h, w), cfg['patches']['label_thickness'])
    return lanes.to_topview(img, label, H_road, cam['topview_wh'])[1]


def lane_tags(cfg: dict, gts: dict) -> dict:
    """{image_id: difficulty tag or None}; tags are computed once by `prep` (heuristic or manual override)."""
    tag_csv = os.path.join(cfg['paths']['cache'], 'tusimple_tags.csv')
    tag_map = dict(pd.read_csv(tag_csv, dtype=str)[['image_id', 'tag']].values) if os.path.exists(tag_csv) else {}
    if not tag_map:
        log.warning('no %s: per-tag rows will be "untagged"', tag_csv)
    return {i: tag_map.get(i) for i in gts}


def paired_per_image(tables: dict, names: list[str], pairs: list) -> pd.DataFrame:
    """One row per image: pred_present / mae / valid / mae_penalized per arm (suffix _<arm>) and
    mae_diff_<b>_vs_<a> for every pair (nan unless the image is valid in both arms). E1 and E1b."""
    arm_cols = ['pred_present', 'mae', 'valid', 'mae_penalized']
    per_img = tables[names[0]].rename(columns={k: f'{k}_{names[0]}' for k in arm_cols})
    for n in names[1:]:
        per_img = per_img.merge(tables[n][['image_id'] + arm_cols].rename(columns={k: f'{k}_{n}' for k in arm_cols}),
                                on='image_id')
    for a, b in pairs:
        both = per_img[f'valid_{a}'].astype(bool) & per_img[f'valid_{b}'].astype(bool)
        per_img[f'mae_diff_{b}_vs_{a}'] = np.where(both, per_img[f'mae_{b}'] - per_img[f'mae_{a}'], np.nan)
    return per_img


def arm_summary(preds: dict, gts: dict) -> dict:
    """evaluate.lane_summary for one arm (gt-driven: missing predictions count as invalid)."""
    from rsa import evaluate
    return evaluate.lane_summary(evaluate.lane_eval_table(preds, gts))


def pick_best(rows: list[dict], valid_tol: float) -> dict:
    """Tuning rule (validation only).

    Objective: lowest mae_valid, but only among settings whose valid_fraction is within
    valid_tol of the best valid_fraction in the grid. Why: mae_valid alone rewards strict
    settings that give up on hard images (they leave the valid set), so the valid fraction acts
    as a guard. Remaining ties keep the earlier grid entry (grids are listed default first).
    """
    best_vf = max(r['valid_fraction'] for r in rows if np.isfinite(r['valid_fraction']))
    ok = [r for r in rows if r['valid_fraction'] >= best_vf - valid_tol and np.isfinite(r['mae_valid'])]
    return min(ok, key=lambda r: r['mae_valid']) if ok else rows[0]


def tuned_path(cfg: dict) -> str:
    return os.path.join(cfg['paths']['runs'], cfg['name'], 'tuned.yaml')


def check_tuned(cfg: dict, allow_untuned: bool) -> str:
    """Refuse to touch the test split unless the config holds the values tuned on validation."""
    path = tuned_path(cfg)
    problem = None
    if not os.path.exists(path):
        problem = f'{path} is missing: lane thresholds were not tuned on validation'
    else:
        with open(path) as f:
            tuned = yaml.safe_load(f)['values']
        diff = {k: (cfg_get(cfg, k), v) for k, v in tuned.items() if cfg_get(cfg, k) != v}
        if diff:
            problem = f'config values differ from {path} (config, tuned): {diff}'
    if problem is None:
        return 'tuned'
    if not allow_untuned:
        raise SystemExit(f'{problem}. Run `python main.py tune <config>` and paste the printed lines, '
                         'or pass --allow-untuned (the result is then marked UNTUNED).')
    log.warning('!' * 60)
    log.warning('UNTUNED RUN ON THE TEST SPLIT: %s', problem)
    log.warning('!' * 60)
    return f'UNTUNED: {problem}'


def lane_scorer(cfg: dict):
    """Patch scorer from paths.lane_weights, training the lane CNN first if it is missing."""
    from rsa import models
    lane_w = cfg['paths']['lane_weights']
    if not os.path.exists(lane_w):
        lane_w = train_if_missing(dict(cfg['train']['lane_cnn'], device=cfg.get('device', 'auto')),
                                  cfg, os.path.dirname(lane_w))
    return models.make_patch_scorer(lane_w, models.get_device(cfg.get('device', 'auto'))), lane_w


# ---------------------------------------------------------------- validation tuning and preprocessing

# Grids used when the config has no `tune:` block. Default values come first so ties keep them.
DEFAULT_TUNE = {'residual_threshold': [8.0, 4.0, 12.0], 'min_inliers': [50, 30, 100],
                'patch_threshold': [0.5, 0.3, 0.4, 0.6, 0.7, 0.8], 'valid_tol': 0.02,
                # soft CNN arm (lane.soft.*); kept here, not in the configs' tune block, so the
                # config key-parity test does not force these grids into every config.
                'soft_unscored_weight': [0.5, 0.25, 1.0], 'soft_min_weight': [0.1, 0.0, 0.3], 'soft_gamma': [1, 2]}


def run_tune(cfg: dict) -> dict:
    """Tune lane thresholds on the TuSimple VAL split (never test).

    Step 1, classical arm: grid over lane.fit.residual_threshold x lane.fit.min_inliers. These are
    shared by both E1 arms, so they are fixed first on the classical arm.
    Step 2, CNN arm: grid over lane.patch.threshold with the step-1 fit values.
    Step 3, soft CNN arm: grid over lane.soft.unscored_weight x min_weight x gamma with the step-1
    fit values (the CNN score map is computed once per image and shared by all soft settings).
    Rule: see pick_best. Writes runs/<name>/tuned.yaml and prints lines to paste into configs.
    """
    from rsa import lanes
    tc = {**DEFAULT_TUNE, **(cfg.get('tune') or {})}
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    cam = load_camera(cfg)
    H_road, H_inv = lanes.road_homography(cam)
    wh, rows_y = cam['topview_wh'], cfg['eval_rows']
    df, gts = lane_split(cfg, 'val')

    def prepare(row, img):
        # Candidates and warp do not depend on the tuned keys, so they are computed once per image.
        mask = lanes.candidates(img, cam, cfg)
        top_img, top_mask = lanes.to_topview(img, mask, H_road, wh)
        return {'top_img': top_img, 'top_mask': top_mask}

    def fit_arm(c, scorer=None):
        def fn(state):
            m = state['top_mask']
            if scorer is not None:
                m, _ = lanes.patch_filter(state['top_img'], m, scorer, c)
            ln, _, _ = lanes.fit(m, c)
            return {'x_at_rows': lanes.to_image(ln, H_inv, wh, rows_y)}
        return fn

    # Step 1: classical fit grid.
    grid1 = [(r, m) for r in tc['residual_threshold'] for m in tc['min_inliers']]
    cfgs1 = {f'r{r}_m{m}': cfg_set(cfg_set(cfg, 'lane.fit.residual_threshold', r), 'lane.fit.min_inliers', m)
             for r, m in grid1}
    preds, _, _ = lane_pass(df, prepare, [(n, fit_arm(c)) for n, c in cfgs1.items()])
    rows1 = [{'setting': n, 'residual_threshold': r, 'min_inliers': m, **arm_summary(preds[n], gts)}
             for n, (r, m) in zip(cfgs1, grid1)]
    best1 = pick_best(rows1, tc['valid_tol'])
    cfg_fit = cfgs1[best1['setting']]

    # Step 2: patch threshold for the CNN arm, with the chosen fit values (classical row for reference).
    scorer, lane_w = lane_scorer(cfg)
    cfgs2 = {f't{t}': cfg_set(cfg_fit, 'lane.patch.threshold', t) for t in tc['patch_threshold']}
    arms2 = [('classical', fit_arm(cfg_fit))] + [(n, fit_arm(c, scorer)) for n, c in cfgs2.items()]
    preds2, _, _ = lane_pass(df, prepare, arms2)
    rows2 = [{'setting': n, 'patch_threshold': t, **arm_summary(preds2[n], gts)}
             for n, t in zip(cfgs2, tc['patch_threshold'])]
    best2 = pick_best(rows2, tc['valid_tol'])
    ref = {'setting': 'classical (reference)', 'patch_threshold': None, **arm_summary(preds2['classical'], gts)}

    # Step 3: soft arm knobs, fit values from step 1 (classical and tuned hard arm for reference).
    def prepare_scores(row, img):
        st = prepare(row, img)
        st['score_map'], _ = lanes.patch_scores(st['top_img'], st['top_mask'], scorer, cfg_fit)
        return st

    def soft_arm(c):
        def fn(state):
            w = lanes.weights_from_scores(state['score_map'], state['top_mask'], c)
            ln, _, _ = lanes.fit(state['top_mask'], c, weights=w)
            return {'x_at_rows': lanes.to_image(ln, H_inv, wh, rows_y)}
        return fn

    grid3 = [(u, m, g) for u in tc['soft_unscored_weight'] for m in tc['soft_min_weight'] for g in tc['soft_gamma']]
    cfgs3 = {}
    for u, m, g in grid3:
        c = cfg_set(cfg_fit, 'lane.soft', {'unscored_weight': u, 'min_weight': m, 'gamma': g})
        cfgs3[f'u{u}_m{m}_g{g}'] = cfg_set(cfg_set(c, 'lane.patch_filter', True), 'lane.patch_filter_mode', 'soft')
    cfg_hard = cfg_set(cfg_fit, 'lane.patch.threshold', best2['patch_threshold'])
    arms3 = ([('classical', fit_arm(cfg_fit)), ('cnn_hard', fit_arm(cfg_hard, scorer))]
             + [(n, soft_arm(c)) for n, c in cfgs3.items()])
    preds3, _, _ = lane_pass(df, prepare_scores, arms3)
    rows3 = [{'setting': n, 'unscored_weight': u, 'min_weight': m, 'gamma': g, **arm_summary(preds3[n], gts)}
             for n, (u, m, g) in zip(cfgs3, grid3)]
    best3 = pick_best(rows3, tc['valid_tol'])
    refs3 = [{'setting': f'{n} (reference)', **arm_summary(preds3[n], gts)} for n in ('classical', 'cnn_hard')]

    values = {'lane.fit.residual_threshold': best1['residual_threshold'],
              'lane.fit.min_inliers': best1['min_inliers'],
              'lane.patch.threshold': best2['patch_threshold'],
              'lane.soft.unscored_weight': best3['unscored_weight'],
              'lane.soft.min_weight': best3['min_weight'],
              'lane.soft.gamma': best3['gamma']}
    rule = (f"lowest mae_valid among settings with valid_fraction >= best - {tc['valid_tol']}; "
            'ties keep the earlier grid entry')
    os.makedirs(out_dir, exist_ok=True)
    with open(tuned_path(cfg), 'w') as f:
        yaml.safe_dump({'values': values, 'rule': rule, 'split': 'tusimple val', 'n_images': len(df),
                        'lane_weights': lane_w}, f, sort_keys=False)
    t1, t2, t3 = pd.DataFrame(rows1), pd.DataFrame(rows2 + [ref]), pd.DataFrame(rows3 + refs3)
    t1.to_csv(os.path.join(out_dir, 'tune_fit.csv'), index=False)
    t2.to_csv(os.path.join(out_dir, 'tune_patch_threshold.csv'), index=False)
    t3.to_csv(os.path.join(out_dir, 'tune_soft.csv'), index=False)
    cols = ['setting', 'n_with_gt', 'valid_fraction', 'mae_valid', 'mae_penalized']
    print(t1[cols].to_string(index=False), '\n')
    print(t2[cols].to_string(index=False), '\n')
    print(t3[cols].to_string(index=False), '\n')
    print(f'rule: {rule}\nwrote {tuned_path(cfg)}\nPaste into configs (E1..E4, demo):')
    print(f"  lane.fit:   residual_threshold: {values['lane.fit.residual_threshold']}")
    print(f"  lane.fit:   min_inliers: {values['lane.fit.min_inliers']}")
    print(f"  lane.patch: threshold: {values['lane.patch.threshold']}")
    print(f"  lane.soft:  {{unscored_weight: {values['lane.soft.unscored_weight']}, "
          f"min_weight: {values['lane.soft.min_weight']}, gamma: {values['lane.soft.gamma']}}}")
    return values


# E1b grids (main.py tune <cfg> --steps 45). Kept here, not in the configs' tune block, for the same
# key-parity reason as the soft grids. Defaults first, so ties keep them.
#   quad_max_abs_a: |a| cap; bend over the 720-row top view = |a| * 720**2 / 4 = 39, 10, 19, 78, 156 px.
#   temporal_q: process noise (px^2) with r = lane.temporal.r fixed; q/r sets the steady Kalman gain
#     (q = r: K ~ 0.62; q = 1e6: K ~ 1, i.e. no smoothing, only the tracked prior and the gate).
#   temporal_gate_px: 1e9 = no gate.
E1B_TUNE = {'quad_max_abs_a': [3.0e-4, 7.5e-5, 1.5e-4, 6.0e-4, 1.2e-3], 'quad_min_span': [0.5, 0.3, 0.7],
            # q and gate extended once (1, 0.25 and 20, 15) after the first val run put the optimum on the
            # grid edge (q 4, gate 30); still validation only.
            'temporal_q': [16.0, 4.0, 64.0, 1.0e6, 1.0, 0.25], 'temporal_gate_px': [60.0, 30.0, 100.0, 1.0e9, 20.0, 15.0],
            'temporal_reacq_k': [3, 5]}


def run_tune_e1b(cfg: dict) -> dict:
    """Tune the E1b knobs on the TuSimple VAL split (never test), with the same pick_best rule as run_tune.

    Step 4, quadratic model (single frame, hard-CNN evidence): lane.fit.quad_max_abs_a x quad_min_span.
    Step 5, temporal filter (hard-CNN evidence, line model): lane.temporal.q x gate_px x reacq_k
    (r, reacq_tol and max_miss stay at their config values). The cnn_quad_temporal arm reuses both results
    (not tuned jointly). The fit / patch / soft values (steps 1-3) are taken from the config as they are
    (tuned before in runs/E1/tuned.yaml) and copied into runs/<name>/tuned.yaml so check_tuned sees all keys.
    All arms run in one clip_pass, so candidates and CNN scores are computed once per frame.
    """
    from rsa import lanes
    g = E1B_TUNE
    tc = {**DEFAULT_TUNE, **(cfg.get('tune') or {})}
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    cam = load_camera(cfg)
    df, gts = lane_split(cfg, 'val')
    scorer, lane_w = lane_scorer(cfg)
    hard = cfg_set(cfg_set(cfg, 'lane.patch_filter', True), 'lane.patch_filter_mode', 'hard')
    arms = [{'name': 'classical', 'cfg': cfg_set(cfg, 'lane.patch_filter', False), 'cnn': False, 'temporal': False},
            {'name': 'cnn', 'cfg': hard, 'cnn': True, 'temporal': False}]
    grid4 = [(a, s) for a in g['quad_max_abs_a'] for s in g['quad_min_span']]
    for a, s in grid4:
        c = cfg_set(cfg_set(cfg_set(hard, 'lane.fit.model', 'quadratic'), 'lane.fit.quad_max_abs_a', a),
                    'lane.fit.quad_min_span', s)
        arms.append({'name': f'quad_a{a:g}_s{s:g}', 'cfg': c, 'cnn': True, 'temporal': False})
    grid5 = [(q, gp, k) for q in g['temporal_q'] for gp in g['temporal_gate_px'] for k in g['temporal_reacq_k']]
    for q, gp, k in grid5:
        c = cfg_set(cfg_set(cfg_set(hard, 'lane.temporal.q', q), 'lane.temporal.gate_px', gp), 'lane.temporal.reacq_k', k)
        arms.append({'name': f'temp_q{q:g}_g{gp:g}_k{k}', 'cfg': c, 'cnn': True, 'temporal': True})
    preds, _, _, _ = clip_pass(df, cfg, cam, arms, scorer)
    refs = [{'setting': f'{n} (reference)', **arm_summary(preds[n], gts)} for n in ('classical', 'cnn')]
    rows4 = [{'setting': f'quad_a{a:g}_s{s:g}', 'quad_max_abs_a': a, 'quad_min_span': s,
              **arm_summary(preds[f'quad_a{a:g}_s{s:g}'], gts)} for a, s in grid4]
    rows5 = [{'setting': f'temp_q{q:g}_g{gp:g}_k{k}', 'q': q, 'gate_px': gp, 'reacq_k': k,
              **arm_summary(preds[f'temp_q{q:g}_g{gp:g}_k{k}'], gts)} for q, gp, k in grid5]
    best4, best5 = pick_best(rows4, tc['valid_tol']), pick_best(rows5, tc['valid_tol'])
    values = {k: cfg_get(cfg, k) for k in ('lane.fit.residual_threshold', 'lane.fit.min_inliers', 'lane.patch.threshold',
                                           'lane.soft.unscored_weight', 'lane.soft.min_weight', 'lane.soft.gamma')}
    values.update({'lane.fit.quad_max_abs_a': best4['quad_max_abs_a'], 'lane.fit.quad_min_span': best4['quad_min_span'],
                   'lane.temporal.q': best5['q'], 'lane.temporal.gate_px': best5['gate_px'],
                   'lane.temporal.reacq_k': best5['reacq_k']})
    rule = (f"lowest mae_valid among settings with valid_fraction >= best - {tc['valid_tol']}; "
            'ties keep the earlier grid entry')
    os.makedirs(out_dir, exist_ok=True)
    with open(tuned_path(cfg), 'w') as f:
        yaml.safe_dump({'values': values, 'rule': rule, 'split': 'tusimple val', 'n_images': len(df),
                        'steps': '4 (quadratic), 5 (temporal); steps 1-3 values copied from the config '
                                 '(tuned in runs/E1/tuned.yaml)', 'lane_weights': lane_w}, f, sort_keys=False)
    t4, t5 = pd.DataFrame(rows4 + refs), pd.DataFrame(rows5 + refs)
    t4.to_csv(os.path.join(out_dir, 'tune_quadratic.csv'), index=False)
    t5.to_csv(os.path.join(out_dir, 'tune_temporal.csv'), index=False)
    cols = ['setting', 'n_with_gt', 'valid_fraction', 'mae_valid', 'median_mae_valid', 'mae_penalized']
    print(t4[cols].to_string(index=False), '\n')
    print(t5[cols].to_string(index=False), '\n')
    print(f'rule: {rule}\nwrote {tuned_path(cfg)}\nPaste into configs (all):')
    print(f"  lane.fit: quad_max_abs_a: {values['lane.fit.quad_max_abs_a']}, quad_min_span: {values['lane.fit.quad_min_span']}")
    print(f"  lane.temporal: q: {values['lane.temporal.q']}, gate_px: {values['lane.temporal.gate_px']}, "
          f"reacq_k: {values['lane.temporal.reacq_k']}")
    return values


# E1c grids (main.py tune <cfg> --steps 6): lane-change knobs of lanes.sequence_step / track_step (lane.temporal.*),
# on top of the E1b values. Defaults (= E1b) first, so ties keep them. Grid 2 was added after grid 1: init_tol
# extended once (grid-1 optimum 0.15 on the edge), new width_source knob; gate_sigma and reacq_mode 'side' gave
# nothing in grid 1 and stay at their E1b values. Validation only; pick_best over the union of both grids.
E1C_TUNE = [
    dict(assoc=['side', 'nearest'], swap_centre=[False, True], swap_margin=[0.0, 10.0, 20.0], init_tol=[0.25, 0.15, 0.35],
         gate_sigma=[0.0, 3.0], reacq_mode=['both_shift', 'side'], max_miss=[5, 3], implied_side=[False, True]),
    dict(assoc=['side', 'nearest'], swap_centre=[False, True], swap_margin=[0.0, 10.0, 20.0],
         init_tol=[0.25, 0.15, 0.35, 0.10, 0.05], max_miss=[5, 3], implied_side=[False, True],
         width_source=['calibrated', 'tracked'])]
E1C_DEFAULTS = {'assoc': 'side', 'init_tol': 0.25, 'swap_centre': False, 'swap_margin': 0.0, 'gate_sigma': 0.0,
                'reacq_mode': 'both_shift', 'max_miss': 5, 'implied_side': False, 'width_source': 'calibrated'}


def e1c_grid(g: dict) -> list[dict]:
    """Settings of one E1C_TUNE grid without no-op repeats: swap and init_tol act only with assoc nearest,
    swap_margin only with swap, width_source 'tracked' only through the width prior (nearest) or implied_side."""
    out = []
    for v in itertools.product(*g.values()):
        k = dict(zip(g, v))
        if k['assoc'] == 'side' and (k['swap_centre'] or k['init_tol'] != 0.25):
            continue
        if k['assoc'] == 'side' and not k['implied_side'] and k.get('width_source') == 'tracked':
            continue
        if not k['swap_centre'] and k['swap_margin'] != 0.0:
            continue
        out.append(k)
    return out


def run_tune_e1c(cfg: dict) -> dict:
    """Tune the E1c lane-change knobs on the TuSimple VAL split (never test), rule pick_best over both grids.

    Hard-CNN evidence, line model, every other value from the config (the E1b-tuned ones, copied into
    runs/<name>/tuned.yaml so check_tuned sees all keys). All settings run in one clip_pass (evidence once per
    frame, side fits shared through the fit cache). Writes tune_lanechange_grid{1,2}.csv and tuned.yaml."""
    tc = {**DEFAULT_TUNE, **(cfg.get('tune') or {})}
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    cam = load_camera(cfg)
    df, gts = lane_split(cfg, 'val')
    scorer, lane_w = lane_scorer(cfg)
    hard = cfg_set(cfg_set(cfg_set(cfg, 'lane.patch_filter', True), 'lane.patch_filter_mode', 'hard'), 'lane.fit.model', 'line')
    grids = [e1c_grid(g) for g in E1C_TUNE]
    arms = []
    for gi, grid in enumerate(grids, start=1):
        for k in grid:
            c = hard
            for key, v in {**E1C_DEFAULTS, **k}.items():
                c = cfg_set(c, f'lane.temporal.{key}', v)
            arms.append({'name': f"g{gi} " + ' '.join(f'{a}={b}' for a, b in k.items()), 'cfg': c, 'cnn': True,
                         'temporal': True, 'setting': k, 'grid': gi})
    preds, _, _, _ = clip_pass(df, cfg, cam, arms, scorer)
    rows = {1: [], 2: []}
    for a in arms:
        rows[a['grid']].append({'setting': a['name'][3:], **a['setting'], **arm_summary(preds[a['name']], gts)})
    best = pick_best(rows[1] + rows[2], tc['valid_tol'])
    keys = ('lane.fit.residual_threshold', 'lane.fit.min_inliers', 'lane.patch.threshold', 'lane.soft.unscored_weight',
            'lane.soft.min_weight', 'lane.soft.gamma', 'lane.fit.quad_max_abs_a', 'lane.fit.quad_min_span',
            'lane.temporal.q', 'lane.temporal.gate_px', 'lane.temporal.reacq_k')
    values = {k: cfg_get(cfg, k) for k in keys}
    values.update({f'lane.temporal.{k}': (best[k] if k in best and not pd.isna(best[k]) else d)
                   for k, d in E1C_DEFAULTS.items()})
    rule = (f"lowest mae_valid among settings with valid_fraction >= best - {tc['valid_tol']} (both grids); "
            'ties keep the earlier grid entry')
    os.makedirs(out_dir, exist_ok=True)
    for gi in (1, 2):
        pd.DataFrame(rows[gi]).to_csv(os.path.join(out_dir, f'tune_lanechange_grid{gi}.csv'), index=False)
    with open(tuned_path(cfg), 'w') as f:
        yaml.safe_dump({'values': values, 'rule': rule, 'split': 'tusimple val', 'n_images': len(df),
                        'steps': '6 (E1c lane-change knobs, grids 1 and 2) on top of the E1b values',
                        'lane_weights': lane_w}, f, sort_keys=False)
    print(f"rule: {rule}\nbest: {best['setting']} (valid {best['valid_fraction']:.4f}, MAE {best['mae_valid']:.3f})")
    print(f'wrote {tuned_path(cfg)}; paste into configs/E1c.yaml lane.temporal:')
    print('  ' + ', '.join(f"{k.split('.')[-1]}: {v}" for k, v in values.items() if k.startswith('lane.temporal.')))
    return values


def run_preproc(cfg: dict) -> dict:
    """Preprocessing comparison on VAL: lane.color {gray, hsv} x lane.filter {gaussian, bilateral}.

    Per setting: candidate pixel precision / recall in the top view against the warped label
    (pooled over images: counts summed first), recall over painted label pixels only (removes
    TuSimple dash gaps from the denominator), and classical lane MAE / valid fraction.
    """
    from rsa import evaluate, lanes
    pc = {'colors': ['gray', 'hsv'], 'filters': ['gaussian', 'bilateral'], 'tol_px': 5.0,
          **(cfg.get('preproc') or {})}
    out_dir = os.path.join(cfg['paths']['runs'], f"{cfg['name']}_preproc")
    cam = load_camera(cfg)
    H_road, H_inv = lanes.road_homography(cam)
    wh, th = cam['topview_wh'], cfg['lane']['tophat']
    df, gts = lane_split(cfg, 'val')

    def prepare(row, img):
        top_label = warped_label(cfg, cam, H_road, row, img)
        top_gray = cv2.cvtColor(lanes.to_topview(img, top_label, H_road, wh)[0], cv2.COLOR_BGR2GRAY)
        return {'img': img, 'top_label': top_label,
                'marking': evaluate.tophat_marking_mask(top_gray, th['ksize'], th['thresh'])}

    def arm(c):
        def fn(state):
            mask = lanes.candidates(state['img'], cam, c)
            _, top_mask = lanes.to_topview(state['img'], mask, H_road, wh)
            pr = evaluate.candidate_pr(top_mask, state['top_label'], pc['tol_px'], state['marking'])
            ln, _, _ = lanes.fit(top_mask, c)
            keep = ('n_pred', 'n_label', 'n_pred_near_label', 'n_label_near_pred',
                    'n_label_marking', 'n_label_marking_near_pred')
            return {'x_at_rows': lanes.to_image(ln, H_inv, wh, cfg['eval_rows']),
                    'extra': {k: pr[k] for k in keep if k in pr}}
        return fn

    settings = {f'{col}+{flt}': cfg_set(cfg_set(cfg, 'lane.color', col), 'lane.filter', flt)
                for col in pc['colors'] for flt in pc['filters']}
    preds, _, extras = lane_pass(df, prepare, [(n, arm(c)) for n, c in settings.items()])
    ex = pd.DataFrame(extras)
    rows = []
    for n in settings:
        e = ex[ex['arm'] == n].sum(numeric_only=True) if len(ex) else pd.Series(dtype=float)

        def ratio(a, b):
            return float(e[a] / e[b]) if b in e and e[b] > 0 else np.nan
        s = arm_summary(preds[n], gts)
        rows.append({'setting': n, 'precision': ratio('n_pred_near_label', 'n_pred'),
                     'recall': ratio('n_label_near_pred', 'n_label'),
                     'recall_marking': ratio('n_label_marking_near_pred', 'n_label_marking'),
                     **{k: s[k] for k in ('n_with_gt', 'valid_fraction', 'mae_valid', 'mae_penalized')}})
    table = pd.DataFrame(rows)
    metrics = {'name': f"{cfg['name']}_preproc", 'hardware': evaluate.hardware_string(), 'split': 'tusimple val',
               'tol_px': pc['tol_px'], 'settings': rows,
               'note': 'choose on validation; copy lane.color / lane.filter of the chosen row into the configs'}
    evaluate.write_metrics(out_dir, metrics, [('Preprocessing on validation (top view, pooled pixel counts)', table)])
    print(table.to_string(index=False))
    return metrics


# ---------------------------------------------------------------- experiments

def run_e1(cfg: dict, allow_untuned: bool = False) -> dict:
    """E1: classical vs CNN lane candidates (hard filter, soft weights), same RANSAC, TuSimple test.

    Arms come from cfg['arms'] (default: classical, cnn); each arm sets only lane.patch_filter and
    lane.patch_filter_mode (hard | soft), and optionally fit_method -> lane.fit.method (E12: ransac | hough). All arms run on the same image; per-image paired
    differences give the bootstrap CIs for every pair of e1_pairs (each arm vs classical, soft vs hard).
    Attribution per tag: share of false candidate pixels the CNN step removes (top view, label
    warped with the same H_road; weighted mass for the soft arm), and the change in valid fraction.
    Refuses to run on test unless the config holds the values tuned on validation (or allow_untuned).
    """
    from rsa import evaluate, lanes
    tuned = check_tuned(cfg, allow_untuned)
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    arms = cfg.get('arms') or [{'name': 'classical', 'patch_filter': False},
                               {'name': 'cnn', 'patch_filter': True}]
    names = [a['name'] for a in arms]
    scorer, lane_w = lane_scorer(cfg)
    cam = load_camera(cfg)
    H_road, _ = lanes.road_homography(cam)
    df, gts = lane_split(cfg, 'test')
    tags = lane_tags(cfg, gts)

    def prepare(row, img):
        return {'img': img, 'top_label': warped_label(cfg, cam, H_road, row, img)}

    def arm_fn(c, sc):
        def fn(state):
            res = lanes.run_lanes(state['img'], cam, c, score_patches=sc)
            out = {'x_at_rows': res['x_at_rows'], 'timings_ms': res['timings_ms']}
            if sc is not None:
                if res.get('top_weights') is not None:
                    out['extra'] = soft_removed_shares(res['top_mask'], res['top_weights'],
                                                       float(c['lane']['soft']['min_weight']), state['top_label'])
                else:
                    out['extra'] = evaluate.removed_candidate_shares(res['top_mask'], res['top_mask_filtered'],
                                                                     state['top_label'])
            return out
        return fn

    def arm_cfg(a):
        c = cfg_set(cfg, 'lane.patch_filter', bool(a['patch_filter']))
        if 'fit_method' in a:                                          # E12 arms only
            c = cfg_set(c, 'lane.fit.method', a['fit_method'])
        return cfg_set(c, 'lane.patch_filter_mode', a.get('patch_filter_mode', 'hard'))

    arm_list = [(a['name'], arm_fn(arm_cfg(a), scorer if a['patch_filter'] else None)) for a in arms]
    preds, timings, shares = lane_pass(df, prepare, arm_list)
    tables = {n: evaluate.lane_eval_table(preds[n], gts, tags) for n in names}
    bs = cfg['bootstrap']
    pairs = e1_pairs(arms)
    paired = {f'{b} - {a}': evaluate.lane_paired_comparison(tables[a], tables[b], n_resamples=bs['n_resamples'],
                                                           seed=cfg.get('seed', 0), confidence=bs['confidence'])
              for a, b in pairs}
    per_img = paired_per_image(tables, names, pairs)
    per_img['mae_diff'] = per_img[f'mae_diff_{pairs[0][1]}_vs_{pairs[0][0]}']   # first pair, for tools/demo/make_examples.py
    sh = pd.DataFrame(shares)
    share_arms = [n for n in names if len(sh) and n in set(sh['arm'])]
    for n in share_arms:
        s = sh[sh['arm'] == n][['image_id', *E1_COUNTS]].rename(columns={k: f'{k}_{n}' for k in E1_COUNTS})
        per_img = per_img.merge(s, on='image_id', how='left')
    os.makedirs(out_dir, exist_ok=True)
    per_img.to_csv(os.path.join(out_dir, 'per_image.csv'), index=False)

    tag_tab = per_tag_e1(per_img, names, pairs, share_arms)
    run_tabs = {n: evaluate.runtime_summary(timings[n]) for n in timings}
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'arms': names,
               'tuning': tuned, 'lane_weights': lane_w,
               'lane_soft': cfg['lane'].get('soft'), 'pairs': [list(pr) for pr in pairs],
               'summary': {n: evaluate.lane_summary(tables[n]) for n in tables},
               'paired_b_minus_a': paired[f'{pairs[0][1]} - {pairs[0][0]}'], 'paired': paired,
               'per_tag': tag_tab.to_dict('records'),
               'runtime_ms': {n: t.to_dict('records') for n, t in run_tabs.items()}}
    summ = pd.DataFrame([{'arm': n, **{k: v for k, v in metrics['summary'][n].items()
                                       if k in ('n_with_gt', 'n_valid', 'valid_fraction', 'mae_valid',
                                                'median_mae_valid', 'mae_penalized')}} for n in tables])
    ci = pd.DataFrame([{'pair (b - a)': key, 'quantity': k, **{kk: pr[k][kk] for kk in ('mean', 'low', 'high', 'n')}}
                       for key, pr in paired.items() for k in ('mae_diff', 'valid_diff', 'mae_penalized_diff')])
    counts = pd.DataFrame([{'pair (b - a)': key, **pr['counts']} for key, pr in paired.items()])
    acc_cols = ['tag', 'n'] + [c for c in tag_tab.columns if c.startswith(('mae_', 'valid_'))]
    attr_cols = ['tag', 'n'] + [c for c in tag_tab.columns if c.startswith('share_')]
    evaluate.write_metrics(out_dir, metrics, [
        ('Tuning status', tuned),
        ('Lane summary per arm (px, original image)', summ),
        ('Paired differences b - a (95% bootstrap CI; negative MAE = b better)', ci),
        ('Valid/invalid counts (a = first arm of the pair)', counts),
        ('Per tag: MAE (valid images of each arm), paired MAE diffs, valid fraction', tag_tab[acc_cols]),
        ('Per tag: candidate attribution (pooled; soft arm = weighted mass 1 - w removed)', tag_tab[attr_cols])]
        + [(f'Runtime {n} (ms)', t) for n, t in run_tabs.items()])
    return metrics


E1_COUNTS = ('n_false_cand', 'n_false_removed', 'n_true_cand', 'n_true_removed')


def e1_pairs(arms: list) -> list[tuple[str, str]]:
    """Paired comparisons (a, b), reported as b - a: every arm vs the first (classical), plus every
    soft CNN arm vs every hard CNN arm (isolates hard threshold vs soft evidence), plus (E12) every
    hough arm vs the ransac arm with the same candidates."""
    names = [a['name'] for a in arms]
    mode = {a['name']: (a.get('patch_filter_mode', 'hard') if a['patch_filter'] else None) for a in arms}
    pairs = [(names[0], n) for n in names[1:]]
    pairs += [(h, s) for h in names if mode[h] == 'hard' for s in names if mode[s] == 'soft' and (h, s) not in pairs]
    # E12: every hough arm vs the ransac arm with the same candidates (only the line fitter differs).
    meth = {a['name']: a.get('fit_method', 'ransac') for a in arms}
    pairs += [(r, h) for h in names if meth[h] == 'hough' for r in names
              if meth[r] == 'ransac' and mode[r] == mode[h] and (r, h) not in pairs]
    return pairs


def soft_removed_shares(top_mask, weights, min_weight, top_label, tol_px: float = 5.0) -> dict:
    """E1 attribution for the SOFT arm, same counts as evaluate.removed_candidate_shares.

    A soft arm removes no pixel outright, so 'removed' is weighted: each candidate contributes
    1 - w_eff, with w_eff = w, or 0 if w < min_weight (those pixels never reach RANSAC).
    n_false_removed / n_false_cand is then the share of false-candidate MASS removed.
    True / false candidates: within tol_px of the warped label line or not (as the hard arm).
    """
    from rsa import evaluate
    cls = top_mask > 0
    near = evaluate._dist_to(top_label) <= tol_px
    w = np.where(cls & (weights >= min_weight), weights, 0.0).astype(np.float64)
    true_c, false_c = cls & near, cls & ~near
    return {'n_true_cand': int(true_c.sum()), 'n_false_cand': int(false_c.sum()),
            'n_true_removed': float((1.0 - w)[true_c].sum()), 'n_false_removed': float((1.0 - w)[false_c].sum())}


def per_tag_e1(per_img: pd.DataFrame, names: list[str], pairs: list, share_arms: list[str]) -> pd.DataFrame:
    """Per-tag E1 table: MAE and valid fraction per arm, paired MAE diffs, pooled removed shares
    (columns suffixed with the CNN arm name; the soft arm's 'removed' counts are weighted)."""
    from rsa import evaluate
    d = per_img.copy()
    for n in names:
        # Same definition as the per-arm summary (mae_valid): an arm's MAE averages only the images
        # that arm got valid, so the 'overall' row matches the summary table.
        d[f'mae_{n}'] = d[f'mae_{n}'].where(d[f'valid_{n}'].astype(bool))
        d[f'valid_{n}'] = d[f'valid_{n}'].astype(float)
    cols = ([f'mae_{n}' for n in names] + [f'mae_diff_{b}_vs_{a}' for a, b in pairs]
            + [f'valid_{n}' for n in names])
    agg = {c: 'mean' for c in cols}
    count_cols = [f'{k}_{n}' for n in share_arms for k in E1_COUNTS if f'{k}_{n}' in d]
    agg.update({c: 'sum' for c in count_cols})
    tab = evaluate.per_tag_table(d[d['has_gt'].astype(bool)], 'tag', cols + count_cols, agg=agg)
    for n in share_arms:
        if f'n_false_cand_{n}' in tab:
            # Pooled shares: sum counts per tag first, so tiny masks do not weigh like big ones.
            tab[f'share_false_removed_{n}'] = tab[f'n_false_removed_{n}'] / tab[f'n_false_cand_{n}'].replace(0, np.nan)
            tab[f'share_true_removed_{n}'] = tab[f'n_true_removed_{n}'] / tab[f'n_true_cand_{n}'].replace(0, np.nan)
    return tab


# ---------------------------------------------------------------- E12: RANSAC vs probabilistic Hough line fit

def e12_grid(cfg: dict) -> list[dict]:
    """E12 Hough grid from cfg tune.hough (lists per lane.fit.hough key, defaults first): full product."""
    g = cfg['tune']['hough']
    keys = ['threshold', 'min_line_length', 'max_line_gap', 'angle_max_deg', 'rho_theta']
    out = []
    for vals in itertools.product(*[g[k] for k in keys]):
        d = dict(zip(keys, vals))
        rho, theta = d.pop('rho_theta')
        out.append({**d, 'rho': rho, 'theta_deg': theta})
    return out


def run_tune_e12(cfg: dict) -> dict:
    """Tune lane.fit.hough on the TuSimple VAL split (never test) with the pick_best rule.

    Classical candidates, like step 1 of run_tune (fit knobs are shared by the classical and CNN arms, so they
    are fixed on the classical arm). Every other value stays at the E1 values. Peaks and band points come from
    lanes.fit_context once per image, so all settings see the same evidence. Reference rows: RANSAC on the same
    candidates, and the CNN arms (RANSAC, chosen Hough) on val. Writes runs/E12/tune_hough.csv and tuned.yaml.
    """
    from rsa import lanes
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    cam = load_camera(cfg)
    H_road, H_inv = lanes.road_homography(cam)
    wh, rows_y = cam['topview_wh'], cfg['eval_rows']
    df, gts = lane_split(cfg, 'val')
    scorer, lane_w = lane_scorer(cfg)
    base = cfg_set(cfg_set(cfg, 'lane.patch_filter', False), 'lane.fit.method', 'hough')
    grid = e12_grid(cfg)
    cfgs = {'h ' + ' '.join(f'{k}={v}' for k, v in g.items()): cfg_set(base, 'lane.fit.hough', dict(g)) for g in grid}
    ransac = cfg_set(base, 'lane.fit.method', 'ransac')

    def prepare(row, img):
        mask = lanes.candidates(img, cam, cfg)
        top_img, top_mask = lanes.to_topview(img, mask, H_road, wh)
        hard, _ = lanes.patch_filter(top_img, top_mask, scorer, cfg)
        return {'ctx': lanes.fit_context(top_mask, cfg), 'ctx_cnn': lanes.fit_context(hard, cfg)}

    def arm(c, key='ctx'):
        def fn(state):
            s = time.perf_counter()
            ln, _, _ = lanes.fit_frame(state[key], c)
            return {'x_at_rows': lanes.to_image(ln, H_inv, wh, rows_y),
                    'timings_ms': {'fit': (time.perf_counter() - s) * 1000}}
        return fn

    arms = [('ransac (reference)', arm(ransac)), ('cnn ransac (reference)', arm(ransac, 'ctx_cnn'))]
    arms += [(n, arm(c)) for n, c in cfgs.items()]
    preds, timings, _ = lane_pass(df, prepare, arms)
    rows = [{'setting': n, **g, **arm_summary(preds[n], gts),
             'fit_ms_mean': float(np.mean([t['fit'] for t in timings[n]]))} for n, g in zip(cfgs, grid)]
    best = pick_best(rows, cfg['tune']['valid_tol'])
    chosen = {k: best[k] for k in ('rho', 'theta_deg', 'threshold', 'min_line_length', 'max_line_gap', 'angle_max_deg')}
    # CNN candidates with the chosen Hough values (reference only, not used for the choice).
    c_cnn = cfg_set(base, 'lane.fit.hough', dict(chosen))
    preds_c, timings_c, _ = lane_pass(df, prepare, [('cnn hough chosen (reference)', arm(c_cnn, 'ctx_cnn'))])
    refs = [{'setting': n, **arm_summary(p_[n], gts), 'fit_ms_mean': float(np.mean([t['fit'] for t in t_[n]]))}
            for p_, t_, n in ((preds, timings, 'ransac (reference)'), (preds, timings, 'cnn ransac (reference)'),
                              (preds_c, timings_c, 'cnn hough chosen (reference)'))]
    values = {f'lane.fit.hough.{k}': v for k, v in chosen.items()}
    rule = (f"lowest mae_valid among settings with valid_fraction >= best - {cfg['tune']['valid_tol']}; "
            'ties keep the earlier grid entry; classical candidates')
    os.makedirs(out_dir, exist_ok=True)
    with open(tuned_path(cfg), 'w') as f:
        yaml.safe_dump({'values': values, 'rule': rule, 'split': 'tusimple val', 'n_images': len(df),
                        'n_settings': len(grid), 'lane_weights': lane_w,
                        'note': 'RANSAC, candidate and CNN values are the E1 values (runs/E1/tuned.yaml), unchanged'},
                       f, sort_keys=False)
    tab = pd.DataFrame(rows + refs)
    tab.to_csv(os.path.join(out_dir, 'tune_hough.csv'), index=False)
    cols = ['setting', 'valid_fraction', 'mae_valid', 'mae_penalized', 'fit_ms_mean']
    print(tab.sort_values('mae_valid')[cols].head(15).to_string(index=False), '\n')
    print(tab.tail(3)[cols].to_string(index=False), '\n')
    print(f'rule: {rule}\nchosen: {chosen}\nwrote {tuned_path(cfg)}')
    return values


def run_e12(cfg: dict, allow_untuned: bool = False) -> dict:
    """E12: RANSAC vs probabilistic Hough line fit on the same top-view candidates (classical and hard CNN).

    The test pass, metrics, paired BCa CIs and per-tag table are run_e1's (arms switch lane.fit.method via
    fit_method; e1_pairs adds hough vs ransac with the same candidates). Then two extra sections are appended:
    a check that the ransac arms reproduce runs/E1/per_image.csv, and a per-level table (runs/challenges/lane_levels.csv).
    """
    from rsa import evaluate
    metrics = run_e1(cfg, allow_untuned=allow_untuned)
    p, out_dir = cfg['paths'], os.path.join(cfg['paths']['runs'], cfg['name'])
    per_img = pd.read_csv(os.path.join(out_dir, 'per_image.csv'))
    extra = []
    e1_csv = os.path.join(p['runs'], 'E1', 'per_image.csv')
    if os.path.exists(e1_csv):
        old, repro = pd.read_csv(e1_csv), []
        for n in ('classical', 'cnn'):
            m = per_img[['image_id', f'mae_{n}', f'valid_{n}']].merge(
                old[['image_id', f'mae_{n}', f'valid_{n}']], on='image_id', suffixes=('', '_E1'))
            a_, b_ = m[f'mae_{n}'].to_numpy(float), m[f'mae_{n}_E1'].to_numpy(float)
            same = np.isclose(a_, b_, rtol=0, atol=1e-9) | (np.isnan(a_) & np.isnan(b_))
            repro.append({'arm': n, 'n': len(m), 'n_mae_mismatch': int((~same).sum()),
                          'n_valid_mismatch': int((m[f'valid_{n}'].astype(bool) != m[f'valid_{n}_E1'].astype(bool)).sum())})
        metrics['repro_vs_E1'] = repro
        extra.append(('RANSAC arms vs runs/E1/per_image.csv (0 mismatches = E1 reproduced)', pd.DataFrame(repro)))
    lv_csv = os.path.join(p['runs'], 'challenges', 'lane_levels.csv')
    if os.path.exists(lv_csv):
        lv = per_img.drop(columns=['tag'], errors='ignore').merge(
            pd.read_csv(lv_csv)[['image_id', 'level']], on='image_id', how='left')
        names = metrics['arms']
        d = lv[lv['has_gt'].astype(bool)].copy()
        for n in names:
            d[f'mae_{n}'] = d[f'mae_{n}'].where(d[f'valid_{n}'].astype(bool))
            d[f'valid_{n}'] = d[f'valid_{n}'].astype(float)
        cols = ([f'mae_{n}' for n in names] + [c for c in d.columns if c.startswith('mae_diff_') and 'hough' in c]
                + [f'valid_{n}' for n in names])
        tab = evaluate.per_tag_table(d, 'level', cols)
        metrics['per_level'] = tab.to_dict('records')
        tab.to_csv(os.path.join(out_dir, 'per_level.csv'), index=False)
        extra.append(('Per challenge level (runs/challenges/lane_levels.csv): MAE valid, paired diffs, valid fraction', tab))
    evaluate.dump_json(metrics, os.path.join(out_dir, 'metrics.json'))
    with open(os.path.join(out_dir, 'metrics.md'), 'a') as f:
        for title, body in extra:
            f.write(f'\n## {title}\n\n{evaluate.write_markdown_table(body)}\n')
    return metrics


# ---------------------------------------------------------------- E1b: curved lanes and temporal smoothing

def e1b_arm_cfg(cfg: dict, arm: dict) -> dict:
    """Config of one E1b arm: only lane.patch_filter, lane.patch_filter_mode and lane.fit.model change."""
    c = cfg_set(cfg, 'lane.patch_filter', bool(arm['patch_filter']))
    c = cfg_set(c, 'lane.patch_filter_mode', arm.get('patch_filter_mode', 'hard'))
    return cfg_set(c, 'lane.fit.model', arm.get('model', 'line'))


def e1b_arms(cfg: dict) -> list[dict]:
    """cfg['arms'] as clip_pass arms: name, full arm config, cnn (hard filter on), temporal."""
    return [{'name': a['name'], 'cfg': e1b_arm_cfg(cfg, a), 'cnn': bool(a['patch_filter']),
             'temporal': bool(a.get('temporal', False))} for a in cfg['arms']]


def clip_pass(df: pd.DataFrame, cfg: dict, cam: dict, arms: list, scorer) -> tuple[dict, dict, dict, dict]:
    """Run lane arms over TuSimple clips; frame 20 (the labeled frame) is what gets scored.

    arms: list of {'name', 'cfg' (full arm config), 'cnn' (bool: hard patch filter), 'temporal' (bool)}.
    Per frame, candidates, the warp and the CNN filter are computed ONCE and shared by all arms (they do not
    depend on the fit model or the tracker); per frame and mask a fit cache shares side fits for the same
    peak and model (lanes.fit_cached). Single-frame arms look at frame 20 only, so they equal lanes.run_lanes.
    Timings charge each arm only what it would compute on its own: its evidence stages plus the side fits it
    used (the cache keeps each fit's compute time). Failure is a value: an unreadable frame gives the
    trackers a predict-only step; an unreadable frame 20 leaves no prediction for single-frame arms (invalid).
    Returns (preds {arm: {image_id: x_at_rows}}, frame timings {arm: [dict per processed frame]},
    clip timings {temporal arm: [ms per clip]}, tracker stats {temporal arm: [dict per clip]}).
    """
    from rsa import data, lanes
    H_road, H_inv = lanes.road_homography(cam)
    wh, rows_y = cam['topview_wh'], cfg['eval_rows']
    h, w = int(wh[1]), int(wh[0])
    need_cnn = any(a['cnn'] for a in arms)
    any_temporal = any(a['temporal'] for a in arms)
    cfg_cnn = cfg_set(cfg, 'lane.patch_filter', True)
    preds = {a['name']: {} for a in arms}
    ftimes = {a['name']: [] for a in arms}
    ctimes = {a['name']: [] for a in arms if a['temporal']}
    stats = {a['name']: [] for a in arms if a['temporal']}
    for i, row in enumerate(df.itertuples()):
        if i % 200 == 0:
            log.info('clip %d / %d', i, len(df))
        paths = data.clip_frame_paths(row.path) if any_temporal else [row.path]
        tracks = {a['name']: lanes.track_new() for a in arms if a['temporal']}
        clip_ms = {n: 0.0 for n in tracks}
        for k, fpath in enumerate(paths, start=1):
            last = k == len(paths)
            img = cv2.imread(fpath, cv2.IMREAD_COLOR)
            if img is None:
                log.warning('unreadable frame %s: prediction-only step (invalid if single-frame)', fpath)
                for n in tracks:
                    c = next(a['cfg'] for a in arms if a['name'] == n)
                    tracks[n], _ = lanes.track_step(tracks[n], {}, {}, c, h, w)
                    if last:
                        preds[n][row.image_id] = lanes.to_image(lanes.track_lanes(tracks[n], c, h), H_inv, wh, rows_y)
                continue
            t = {}
            s = time.perf_counter()
            mask = lanes.candidates(img, cam, cfg)
            t['candidates'] = (time.perf_counter() - s) * 1000
            s = time.perf_counter()
            top_img, top_mask = lanes.to_topview(img, mask, H_road, wh)
            t['topview'] = (time.perf_counter() - s) * 1000
            masks = {False: top_mask}
            if need_cnn:
                s = time.perf_counter()
                masks[True], _ = lanes.patch_filter(top_img, top_mask, scorer, cfg_cnn)
                t['patch_filter'] = (time.perf_counter() - s) * 1000
            ctx, ctx_ms, caches = {}, {}, {}
            for key, m in masks.items():
                s = time.perf_counter()
                ctx[key] = lanes.fit_context(m, cfg)
                ctx_ms[key], caches[key] = (time.perf_counter() - s) * 1000, {}
            for a in arms:
                n, c, e = a['name'], a['cfg'], a['cnn']
                if a['temporal']:
                    tracks[n], si = lanes.sequence_step(tracks[n], ctx[e], c, caches[e])
                    fit_ms = si['fit_ms']
                elif last:
                    ln, _, fit_ms = lanes.fit_frame(ctx[e], c, None, caches[e])
                else:
                    continue
                tt = {k_: v for k_, v in t.items() if k_ != 'patch_filter' or e}
                tt['fit'] = ctx_ms[e] + fit_ms
                if last:
                    s = time.perf_counter()
                    if a['temporal']:
                        ln = lanes.track_lanes(tracks[n], c, h)
                    preds[n][row.image_id] = lanes.to_image(ln, H_inv, wh, rows_y)
                    tt['to_image'] = (time.perf_counter() - s) * 1000
                tt['total'] = sum(tt.values())
                ftimes[n].append(tt)
                if a['temporal']:
                    clip_ms[n] += tt['total']
        for n, tr in tracks.items():
            ctimes[n].append(clip_ms[n])
            stats[n].append({'image_id': row.image_id,
                             **{k_: tr[k_] for k_ in ('n_rejected', 'n_missing', 'n_reacquired', 'n_dropped')}})
    return preds, ftimes, ctimes, stats


def e1b_pairs(names: list[str]) -> list[tuple[str, str]]:
    """(a, b) reported as b - a: every arm vs cnn (the final E1 arm), every other arm vs classical, and
    cnn_temporal vs classical_temporal (the CNN's contribution under temporal smoothing)."""
    pairs = [('cnn', n) for n in names if n != 'cnn']
    pairs += [('classical', n) for n in names if n not in ('classical', 'cnn')]
    if {'cnn_temporal', 'classical_temporal'} <= set(names):
        pairs.append(('classical_temporal', 'cnn_temporal'))
    return pairs


def wrong_boundary_table(per_img: pd.DataFrame, names: list[str], ref: str = 'cnn',
                         wrong_px: float = 100.0, fixed_px: float = 30.0) -> pd.DataFrame:
    """Images where the reference arm picked a wrong boundary (valid there with MAE > wrong_px: the lane
    width at the bottom eval row is about 500 image px, so > 100 px means a wrong line, not a noisy fit)
    and what each arm makes of them: fixed (valid, MAE <= fixed_px), improved (valid, fixed_px < MAE <=
    wrong_px), still wrong (valid, MAE > wrong_px), invalid."""
    wrong = per_img[f'valid_{ref}'].astype(bool) & (per_img[f'mae_{ref}'] > wrong_px)
    sub = per_img[wrong]
    rows = []
    for n in names:
        v = sub[f'valid_{n}'].astype(bool)
        m = sub[f'mae_{n}']
        rows.append({'arm': n, 'n_wrong_in_ref': int(wrong.sum()), 'fixed': int((v & (m <= fixed_px)).sum()),
                     'improved': int((v & (m > fixed_px) & (m <= wrong_px)).sum()),
                     'still_wrong': int((v & (m > wrong_px)).sum()), 'invalid': int((~v).sum())})
    return pd.DataFrame(rows)


def run_e1b(cfg: dict, allow_untuned: bool = False, split: str = 'test') -> dict:
    """E1b: from the final E1 hard-CNN arm, + quadratic lane model, + temporal smoothing, + both; and
    classical + temporal. Frame 20 of each clip is scored exactly as in E1 (same gts, metrics, bootstrap).
    Also checks that the classical and cnn arms reproduce runs/E1/per_image.csv (line config unchanged)."""
    from rsa import data, evaluate
    tuned = check_tuned(cfg, allow_untuned)
    p, out_dir = cfg['paths'], os.path.join(cfg['paths']['runs'], cfg['name'])
    arms = e1b_arms(cfg)
    names = [a['name'] for a in arms]
    scorer, lane_w = lane_scorer(cfg)
    cam = load_camera(cfg)
    df, gts = lane_split(cfg, split)
    tags = lane_tags(cfg, gts)
    t0 = time.perf_counter()
    preds, ftimes, ctimes, stats = clip_pass(df, cfg, cam, arms, scorer)
    wall_s = time.perf_counter() - t0
    tables = {n: evaluate.lane_eval_table(preds[n], gts, tags) for n in names}
    bs = cfg['bootstrap']
    pairs = e1b_pairs(names)
    paired = {f'{b} - {a}': evaluate.lane_paired_comparison(tables[a], tables[b], n_resamples=bs['n_resamples'],
                                                           seed=cfg.get('seed', 0), confidence=bs['confidence'])
              for a, b in pairs}
    per_img = paired_per_image(tables, names, pairs)
    os.makedirs(out_dir, exist_ok=True)
    per_img.to_csv(os.path.join(out_dir, f'per_image{"" if split == "test" else "_" + split}.csv'), index=False)
    seq = {n: pd.DataFrame(v) for n, v in stats.items()}
    if seq:
        pd.concat([d.assign(arm=n) for n, d in seq.items()]).to_csv(os.path.join(out_dir, 'tracker_stats.csv'),
                                                                    index=False)

    # Regression check against the published E1 run (same line config, same test frames).
    e1_csv = os.path.join(p['runs'], 'E1', 'per_image.csv')
    repro = {}
    if split == 'test' and os.path.exists(e1_csv):
        old = pd.read_csv(e1_csv)
        for n in ('classical', 'cnn'):
            if n in names and f'mae_{n}' in old:
                m = per_img[['image_id', f'mae_{n}', f'valid_{n}']].merge(
                    old[['image_id', f'mae_{n}', f'valid_{n}']], on='image_id', suffixes=('', '_E1'))
                same_v = m[f'valid_{n}'].astype(bool) == m[f'valid_{n}_E1'].astype(bool)
                a_, b_ = m[f'mae_{n}'].to_numpy(float), m[f'mae_{n}_E1'].to_numpy(float)
                same_m = np.isclose(a_, b_, rtol=0, atol=1e-9) | (np.isnan(a_) & np.isnan(b_))
                repro[n] = {'n': int(len(m)), 'n_valid_mismatch': int((~same_v).sum()),
                            'n_mae_mismatch': int((~same_m).sum())}

    d = per_img.copy()
    for n in names:
        d[f'mae_{n}'] = d[f'mae_{n}'].where(d[f'valid_{n}'].astype(bool))
        d[f'valid_{n}'] = d[f'valid_{n}'].astype(float)
    tag_cols = ([f'mae_{n}' for n in names] + [f'mae_diff_{b}_vs_{a}' for a, b in pairs if a == 'cnn']
                + [f'valid_{n}' for n in names])
    tag_tab = evaluate.per_tag_table(d[d['has_gt'].astype(bool)], 'tag', tag_cols)
    wrong = wrong_boundary_table(per_img, names)
    run_tabs = {n: evaluate.runtime_summary(ftimes[n]) for n in names}
    clip_tab = pd.DataFrame([{'arm': n, 'n_clips': len(v), 'frames_per_clip': data.CLIP_FRAMES,
                              'mean_ms_per_clip': float(np.mean(v)), 'median_ms_per_clip': float(np.median(v)),
                              'mean_ms_per_frame': float(np.mean(v)) / data.CLIP_FRAMES}
                             for n, v in ctimes.items() if v])
    seq_tab = pd.DataFrame([{'arm': n, 'clips': len(s_), 'clips_with_reacquire': int((s_['n_reacquired'] > 0).sum()),
                             'mean_rejected_per_clip': float(s_['n_rejected'].mean()),
                             'mean_missing_per_clip': float(s_['n_missing'].mean()),
                             'clips_with_drop': int((s_['n_dropped'] > 0).sum())}
                            for n, s_ in seq.items() if len(s_)])
    metrics = {'name': cfg['name'], 'split': split, 'hardware': evaluate.hardware_string(), 'arms': cfg['arms'],
               'tuning': tuned, 'lane_weights': lane_w, 'fit': cfg['lane']['fit'],
               'temporal': cfg['lane']['temporal'], 'pairs': [list(pr) for pr in pairs], 'wall_s': wall_s,
               'summary': {n: evaluate.lane_summary(tables[n]) for n in names}, 'paired': paired,
               'reproduces_E1': repro, 'wrong_boundary': wrong.to_dict('records'),
               'per_tag': tag_tab.to_dict('records'), 'tracker': seq_tab.to_dict('records'),
               'runtime_ms': {n: t_.to_dict('records') for n, t_ in run_tabs.items()},
               'runtime_clip_ms': clip_tab.to_dict('records')}
    summ = pd.DataFrame([{'arm': n, **{k: v for k, v in metrics['summary'][n].items()
                                       if k in ('n_with_gt', 'n_valid', 'valid_fraction', 'mae_valid',
                                                'median_mae_valid', 'mae_penalized')}} for n in names])
    ci = pd.DataFrame([{'pair (b - a)': key, 'quantity': k, **{kk: pr[k][kk] for kk in ('mean', 'low', 'high', 'n')},
                        'method': pr[k]['method']}
                       for key, pr in paired.items() for k in ('mae_diff', 'valid_diff', 'mae_penalized_diff')])
    counts = pd.DataFrame([{'pair (b - a)': key, **pr['counts']} for key, pr in paired.items()])
    evaluate.write_metrics(out_dir, metrics, [
        ('Tuning status', tuned),
        ('Reproduces runs/E1 (classical, cnn per-image MAE / valid)', json.dumps(repro) if repro else 'not checked'),
        ('Lane summary per arm (px, original image, frame 20)', summ),
        ('Paired differences b - a (95% bootstrap CI; negative MAE = b better)', ci),
        ('Valid/invalid counts (a = first arm of the pair)', counts),
        ('Per tag: MAE (valid images of each arm), paired MAE diffs vs cnn, valid fraction', tag_tab),
        ('Wrong-boundary images of the cnn arm (valid, MAE > 100 px); fixed = MAE <= 30 px', wrong),
        ('Temporal tracker events', seq_tab),
        ('Runtime per clip (temporal arms process 20 frames)', clip_tab)]
        + [(f'Runtime {n} (ms per processed frame)', t_) for n, t_ in run_tabs.items()])
    print(summ.to_string(index=False))
    print(wrong.to_string(index=False))
    return metrics
