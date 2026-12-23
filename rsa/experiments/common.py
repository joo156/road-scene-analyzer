"""Helpers shared by the experiment runners and the command line (main.py).

Run folder names (run_name), training a model only when its run folder is missing (train_if_missing, which refuses
to reuse a run trained with different settings), the CNN seams from weight files (build_seams), SIFT references
(load_refs) and the image list of `main.py predict`.
"""
from __future__ import annotations

import glob
import logging
import os

import yaml

from rsa import pipeline

log = logging.getLogger('rsa')


IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
# Outputs this program writes next to images; never treat them as inputs.
OUTPUT_SUFFIXES = ('_overlay.png', '_topview.png')


# ---------------------------------------------------------------- small helpers

def load_camera(cfg: dict) -> dict:
    """Camera dict (src, dst, topview_wh) from the path in cfg['camera']."""
    from rsa import lanes
    return lanes.load_camera(cfg['camera'])


def list_images(items: list[str]) -> list[str]:
    """Expand files and directories (recursive) into a sorted list of image paths."""
    out = []
    for it in items:
        if os.path.isdir(it):
            for p in glob.glob(os.path.join(it, '**', '*'), recursive=True):
                if p.lower().endswith(IMAGE_EXTS) and not p.endswith(OUTPUT_SUFFIXES):
                    out.append(p)
        elif os.path.isfile(it):
            out.append(it)
        else:
            log.warning('not found: %s', it)
    return sorted(out)


def run_name(tcfg: dict) -> str:
    """Run folder name shared by all experiments, e.g. object_cnn_aug_s0, dense_aug_s1, lane_cnn_s0.

    E2 and E3 share runs with identical settings (object_cnn, augment on, same seed), so a
    model is trained once and reused; train_if_missing guards against silent reuse.
    """
    if tcfg['model'] == 'lane_cnn':
        return f"lane_cnn_s{tcfg.get('seed', 0)}"
    if tcfg.get('data') == 'thermal_crops':                 # E13: thermal_scratch_s0, thermal_finetune_s1, ...
        init = 'finetune' if tcfg.get('init_from') else 'scratch'
        aug = '_aug' if tcfg.get('augment', False) else ''
        return f"thermal_{init}{aug}_s{tcfg.get('seed', 0)}"
    aug = 'aug' if tcfg.get('augment', False) else 'noaug'
    # E5 loss/sampler options add a tag only when they differ from the E2/E3 defaults, so the
    # default runs keep their old folder names (and are reused, never retrained).
    opts = [f"focal{tcfg.get('focal_gamma', 2.0):g}" if tcfg.get('loss', 'ce') == 'focal' else '',
            {'inverse': '', 'sqrt_inverse': 'wsqrt', 'none': 'wnone'}[tcfg.get('class_weights', 'inverse')],
            'balanced' if tcfg.get('sampler', 'shuffle') == 'balanced' else '',
            f"ls{tcfg['label_smoothing']:g}" if float(tcfg.get('label_smoothing', 0.0)) else '']
    tag = ''.join(f'_{o}' for o in opts if o)
    return f"{tcfg['model']}_{aug}{tag}_s{tcfg.get('seed', 0)}"


def train_if_missing(tcfg: dict, cfg: dict, run_dir: str) -> str:
    """Train into run_dir unless best.pt exists with the same settings. Returns the weights path."""
    from rsa import training
    weights = os.path.join(run_dir, 'best.pt')
    saved_cfg = os.path.join(run_dir, 'config.yaml')
    if os.path.exists(weights):
        if os.path.exists(saved_cfg):
            with open(saved_cfg) as f:
                saved = yaml.safe_load(f) or {}
            # device is a runtime choice ('auto' resolves differently per machine), not a training setting.
            diff = {k: (saved.get(k), v) for k, v in tcfg.items()
                    if k in saved and k != 'device' and saved.get(k) != v}
            if diff:
                raise SystemExit(f'{run_dir} was trained with different settings {diff}; '
                                 'delete the folder or change the seed to retrain')
        log.info('reusing %s', weights)
        return weights
    cache = cfg['paths']['cache']
    data_name = tcfg.get('data', 'object_crops')
    if not os.path.exists(os.path.join(cache, f'{data_name}_train.npz')):
        hint = 'prep --which flir' if data_name == 'thermal_crops' else 'prep'
        raise SystemExit(f'missing {cache}/{data_name}_train.npz: run `python main.py {hint}` first')
    log.info('training %s -> %s', tcfg['model'], run_dir)
    training.train(tcfg, cache, run_dir)
    return weights


def object_train_cfg(cfg: dict, arm: dict, seed: int) -> dict:
    """train.object block with one arm's overrides, the seed, the class list and the device."""
    tcfg = dict(cfg['train']['object'])
    tcfg.update({k: v for k, v in arm.items() if k != 'name'})
    tcfg.update(seed=int(seed), classes=list(cfg['object']['classes']), device=cfg.get('device', 'auto'))
    return tcfg


def build_seams(cfg, lane_weights=None, object_weights=None, object_model=None, allow_stub=False):
    """Return (score_patches, classify_crops) from weight files, or dummy seams when allowed.

    A missing lane scorer while lane.patch_filter is true is fatal unless allow_stub, because
    silently running the classical arm would mislabel the result. A missing object model gives
    classify_crops=None (boxes are kept with status not_classified).
    """
    score, classify = None, None
    lane_w = lane_weights or cfg['paths'].get('lane_weights')
    obj_w = object_weights or cfg['paths'].get('object_weights')
    if cfg['lane'].get('patch_filter', False):
        if lane_w and os.path.exists(lane_w):
            from rsa import models
            score = models.make_patch_scorer(lane_w, models.get_device(cfg.get('device', 'auto')))
        elif allow_stub:
            log.warning('lane weights %s not found: using the all-ones dummy scorer (= classical arm)', lane_w)
            score = pipeline.dummy_patch_scorer
        else:
            raise SystemExit(f'lane.patch_filter is true but lane weights {lane_w} do not exist; '
                             'train them, pass --lane-weights, or use --stub')
    if obj_w and os.path.exists(obj_w):
        from rsa import models
        # 'auto': use the val-tuned per-class logit bias (bias.json next to the weights) when present (E5),
        # and the val-fitted temperature (temperature.json, E6) so scores are calibrated probabilities.
        classify = models.make_crop_classifier(obj_w, models.get_device(cfg.get('device', 'auto')), object_model,
                                               logit_bias='auto', temperature='auto')
    elif allow_stub:
        log.warning('object weights %s not found: using the constant dummy classifier', obj_w)
        classify = pipeline.dummy_crop_classifier
    else:
        log.warning('object weights %s not found: boxes will be not_classified', obj_w)
    return score, classify


def load_refs(cfg: dict, ref_dir: str | None):
    """SIFT references from ref_dir (or cfg paths.refs); None when the folder has no images."""
    ref_dir = ref_dir or cfg['paths'].get('refs')
    if not ref_dir or not list_images([ref_dir]):
        return None
    from rsa import sign_matching
    sc = cfg['sign']
    kw = {'max_side': sc['max_ref_side']} if 'max_ref_side' in sc else {}
    return sign_matching.load_references(ref_dir, sc.get('nfeatures', 2000), **kw)


def pm(s: dict, fmt='.3f') -> str:
    """mean +- std cell for seed summaries."""
    return f"{s['mean']:{fmt}} +- {s['std']:{fmt}} (n={s['n']})"
