"""E13: thermal object classes on Teledyne FLIR ADAS v2 crops, trained from scratch vs fine-tuned from the BDD
RGB object CNN (3 seeds each), plus the domain-gap row (the RGB model applied unchanged to thermal crops)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from rsa.experiments.common import object_train_cfg, pm, run_name, train_if_missing


# ---------------------------------------------------------------- E13: thermal object classification

E13_SETS = {'test': 'video test (official video_thermal_test)', 'test_images': 'image test (official images_thermal_val)'}


def load_thermal_split(cfg: dict, split: str) -> tuple[str, dict] | tuple[None, None]:
    """(npz path, arrays) of cache/<train.object.data>_<split>.npz (E13): x, y int64, src, tag (day / night /
    unknown), video. (None, None) when the file does not exist (e.g. no test_images split)."""
    data_name = cfg['train']['object'].get('data', 'thermal_crops')
    path = os.path.join(cfg['paths']['cache'], f'{data_name}_{split}.npz')
    if not os.path.exists(path):
        return None, None
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    n = len(d['y'])
    d['y'] = d['y'].astype(np.int64)
    d['tag'] = d['tag'].astype(str) if 'tag' in d else np.full(n, 'unknown')
    d['src'] = d['src'].astype(str) if 'src' in d else np.full(n, '')
    d['video'] = d['video'].astype(str) if 'video' in d else d['src']
    return path, d


def e13_domain_gap(cfg: dict, x: np.ndarray, y_names: np.ndarray, device) -> tuple[list, list, str]:
    """Domain-gap rows of E13: the RGB BDD object CNN (paths.bdd_object_weights) applied UNCHANGED to thermal
    crops, scored only on crops whose true class it also knows (rsa.thermal.shared_class_metrics).
    Two rows: plain argmax, and with its E5 val-tuned logit bias (bias.json), i.e. as the app runs it.
    Returns (rows, records, status); rows empty and status 'skipped: ...' when the weights are missing."""
    import torch
    from rsa import models, thermal
    w = cfg['paths'].get('bdd_object_weights', 'runs/object_cnn_noaug_s0/best.pt')
    if not w or not os.path.exists(w):
        return [], [], f'skipped: {w} not found'
    bdd_classes = np.asarray(torch.load(w, map_location='cpu', weights_only=True).get('classes') or models.CLASSES,
                             dtype=object)
    shared = [c for c in cfg['object']['classes'] if c in set(bdd_classes)]
    rows, recs = [], []
    for mode, bias in (('plain argmax', None), ('+ E5 logit bias (as deployed)', 'auto')):
        if bias == 'auto' and models.load_logit_bias(w, 'auto') is None:
            continue
        pred_names = bdd_classes[models.make_crop_classifier(w, device, 'object_cnn', logit_bias=bias)(x)[0]]
        gap = thermal.shared_class_metrics(y_names, pred_names, shared)
        outside = int(np.sum(~np.isin(pred_names[np.isin(y_names, shared)], shared)))
        rows.append({'model': f'BDD RGB object CNN, unchanged, {mode}', 'seeds': 1, 'n_scored': gap['n'],
                     'accuracy': f"{gap['accuracy']:.3f}", 'macro_f1_shared': f"{gap['macro_f1']:.3f}",
                     **{f'f1_{c}': f"{gap['per_class'][c]['f1']:.3f}" for c in shared},
                     'predicted_outside_shared': outside})
        recs.append({'weights': w, 'mode': mode, 'bdd_classes': bdd_classes.tolist(),
                     'n_predicted_outside_shared': outside, **gap})
    return rows, recs, f'evaluated: {w}'


def e13_score_set(cfg: dict, split: str, d: dict, trained: list, device, out_dir: str) -> tuple[dict, list]:
    """Score every trained E13 model on one thermal test set -> (metrics block, markdown sections).

    trained: [(arm, seed, weights, run_dir, meta)]. Per set: accuracy, macro-F1, per-class F1 (mean +- std),
    confusion matrices (png per run, table summed over seeds), day / night table, paired comparison of the
    two arms (exact McNemar per seed, paired t over seeds, per-video sign test) and the domain-gap rows.
    Writes confusion_<split>_<arm>_s<seed>.png and predictions_<split>.csv (one row per crop)."""
    from rsa import evaluate, models, thermal
    classes = list(cfg['object']['classes'])
    names = np.asarray(classes, dtype=object)
    label = E13_SETS.get(split, split)
    x, y, tag, video = d['x'], d['y'], d['tag'], d['video']
    min_support = int(cfg.get('e13', {}).get('min_support', 50))
    gap_rows, gap_recs, gap_status = e13_domain_gap(cfg, x, names[y], device)
    shared = gap_recs[0]['shared_classes'] if gap_recs else [c for c in classes if c in models.CLASSES]
    rows, per_run, preds, cms, dn_rows = [], [], {}, {}, []
    pred_cols = {'src': d['src'], 'video': video, 'daynight': tag, 'y_true': names[y]}
    for arm, seed, weights, run_dir, meta in trained:
        pred = models.make_crop_classifier(weights, device, 'object_cnn')(x)[0]
        preds[(arm, seed)] = pred
        pred_cols[f'pred_{arm}_s{seed}'] = names[pred]
        met = evaluate.classification_metrics(y, pred, classes)
        cms[(arm, seed)] = np.asarray(met['confusion'])
        evaluate.save_confusion(met['confusion'], classes, os.path.join(out_dir, f'confusion_{split}_{arm}_s{seed}.png'),
                                title=f'{split} {arm} seed {seed}')
        gap = thermal.shared_class_metrics(names[y], names[pred], shared)
        rows.append({'arm': arm, 'seed': seed, 'accuracy': met['accuracy'], 'macro_f1': met['macro_f1'],
                     **{f'f1_{c}': met['per_class'][c]['f1'] for c in classes},
                     'shared_accuracy': gap['accuracy'], 'shared_macro_f1': gap['macro_f1'],
                     **{f'shared_f1_{c}': gap['per_class'][c]['f1'] for c in shared},
                     'best_epoch': meta.get('best_epoch'), 'best_val_f1': meta.get('best_val_f1'),
                     'train_min': float(meta.get('total_sec', np.nan)) / 60})
        dn_rows += [{'arm': arm, 'seed': seed, **g} for g in thermal.group_metrics(y, pred, tag, classes)]
        per_run.append({'arm': arm, 'seed': seed, 'run_dir': run_dir, **met, 'shared_class_scores': gap})
    runs = pd.DataFrame(rows)
    arm_names = list(dict.fromkeys(r[0] for r in trained))
    seeds_used = list(dict.fromkeys(r[1] for r in trained))
    mets = ['accuracy', 'macro_f1'] + [f'f1_{c}' for c in classes] + ['shared_accuracy', 'shared_macro_f1'] + \
        [f'shared_f1_{c}' for c in shared] + ['train_min']
    seeds = {a: {m: evaluate.seed_summary(runs.loc[runs.arm == a, m]) for m in mets} for a in arm_names}
    table = pd.DataFrame([{'arm': a, **{m: pm(s[m]) for m in ['accuracy', 'macro_f1'] + [f'f1_{c}' for c in classes]},
                           'train_min_per_seed': f"{s['train_min']['mean']:.1f}"} for a, s in seeds.items()])
    counts = np.bincount(y, minlength=len(classes))
    videos_per_class = {c: int(len(set(video[y == i].tolist()))) for i, c in enumerate(classes)}
    support = pd.DataFrame([{'class': c, 'crops': int(counts[i]), 'videos': videos_per_class[c],
                             'low_support': bool(counts[i] < min_support or videos_per_class[c] < 3)}
                            for i, c in enumerate(classes)])

    paired = None
    if len(arm_names) == 2:
        a, b = arm_names
        mc = [{'seed': s, **evaluate.mcnemar_exact(preds[(a, s)] == y, preds[(b, s)] == y)} for s in seeds_used]
        st = evaluate.paired_seed_test(runs.loc[runs.arm == a, 'macro_f1'], runs.loc[runs.arm == b, 'macro_f1'])
        sv = thermal.per_video_sign_test(np.concatenate([preds[(a, s)] == y for s in seeds_used]),
                                         np.concatenate([preds[(b, s)] == y for s in seeds_used]),
                                         np.concatenate([video for _ in seeds_used]))
        paired = {'a': a, 'b': b, 'mcnemar_per_seed': mc, 'macro_f1_seed_test': st, 'per_video_sign_test': sv}
        mc_table = pd.DataFrame([{'seed': m['seed'], f'acc_{a}': m['acc_a'], f'acc_{b}': m['acc_b'],
                                  f'{a}_wrong_{b}_right': m['n01_a_wrong_b_right'],
                                  f'{a}_right_{b}_wrong': m['n10_a_right_b_wrong'], 'mcnemar_p': m['p_value']}
                                 for m in mc])
        paired_text = (evaluate.write_markdown_table(mc_table) + '\n'
                       f"Macro-F1 {b} minus {a} per seed: {', '.join(f'{v:+.3f}' for v in st['diffs'])}; mean "
                       f"{st['mean_diff']:+.3f}, paired t p = {st['p_value_ttest_rel']:.3g} (n = {st['n_seeds']} seeds: "
                       'low power, "not significant" means "not shown").\n\n'
                       f"Per-video sign test (the crops come from {sv['n_videos']} videos; neighbouring frames are near "
                       'duplicates, so per-crop McNemar treats dependent items as independent and its p-values are '
                       f"optimistic): accuracy pooled over seeds, {b} better on {sv['n_b_better']} videos, {a} better on "
                       f"{sv['n_a_better']}, tied {sv['n_tied']}; exact sign test p = {sv['sign_test_p']:.3g}.\n\n"
                       + evaluate.write_markdown_table(pd.DataFrame(sv['per_video']).rename(
                           columns={'acc_a': f'acc_{a}', 'acc_b': f'acc_{b}', 'diff_b_minus_a': f'{b}_minus_{a}'})))
    else:
        paired_text = 'skipped: needs exactly two arms'

    dn_summary = []
    for (arm_n, g), sub in pd.DataFrame(dn_rows).groupby(['arm', 'group'], sort=False):
        dn_summary.append({'arm': arm_n, 'group': g, 'n_crops': int(sub['n'].iloc[0]),
                           'n_videos': int(len(set(video.tolist()))) if g == 'all' else
                           int(len(set(video[tag == g].tolist()))),
                           'accuracy': pm(evaluate.seed_summary(sub['accuracy'])),
                           'macro_f1_present_classes': pm(evaluate.seed_summary(sub['macro_f1_present']))})
    dn_title = (f'{label}: day / night (FLIR metadata; macro-F1 over classes present in the group)'
                if set(tag.tolist()) - {'unknown'} else
                f'{label}: day / night NOT AVAILABLE (no day/night field in coco.json extra_info or index.json)')

    gap_table = pd.DataFrame(gap_rows + [
        {'model': f'thermal {a} (this experiment)', 'seeds': len(seeds_used),
         'n_scored': int(np.isin(names[y], shared).sum()), 'accuracy': pm(seeds[a]['shared_accuracy']),
         'macro_f1_shared': pm(seeds[a]['shared_macro_f1']),
         **{f'f1_{c}': pm(seeds[a][f'shared_f1_{c}']) for c in shared}} for a in arm_names])
    gap_note = (f"Scored ONLY on crops whose true class the RGB model also knows ({', '.join(shared)}); a prediction "
                'outside these classes (bus / motorcycle for the RGB model, person / bicycle for the thermal models) '
                'counts as wrong, and macro-F1 averages the shared classes only. The thermal rows are the same models as '
                f'above, rescored on the same crops with the same rule, so the rows are comparable. Status: {gap_status}.')
    conf_txt = []
    for a in arm_names:
        cm = sum(cms[(a, s)] for s in seeds_used)
        df = pd.DataFrame(cm, columns=[f'pred_{c}' for c in classes])
        df.insert(0, 'true', classes)
        conf_txt.append(f'### {a} (sum over {len(seeds_used)} seeds; rows true, cols predicted)\n\n'
                        + evaluate.write_markdown_table(df))
    pd.DataFrame(pred_cols).to_csv(os.path.join(out_dir, f'predictions_{split}.csv'), index=False)
    block = {'label': label, 'n': int(len(y)), 'class_counts': counts.tolist(), 'videos_per_class': videos_per_class,
             'n_videos': int(len(set(video.tolist()))), 'daynight_counts': dict(pd.Series(tag).value_counts().astype(int)),
             'low_support_classes': support.loc[support.low_support, 'class'].tolist(),
             'seed_summary': seeds, 'paired': paired, 'daynight': dn_rows,
             'domain_gap': {'status': gap_status, 'shared_classes': shared, 'rgb_model': gap_recs}, 'runs': per_run}
    sections = [
        (f'{label}: support (low = fewer than {min_support} crops or fewer than 3 videos; its F1 is not reliable)', support),
        (f'{label}: mean +- std over seeds (plain argmax)', table),
        (f'{label}: paired comparison {" vs ".join(arm_names)} (same crops, same seeds)', paired_text),
        (dn_title, pd.DataFrame(dn_summary)),
        (f'{label}: domain gap, RGB BDD object CNN unchanged on thermal crops (shared classes only)',
         evaluate.write_markdown_table(gap_table) + '\n' + gap_note),
        (f'{label}: confusion matrices', '\n\n'.join(conf_txt)),
        (f'{label}: per seed (learning curves in each run folder)', runs)]
    return block, sections


def run_e13(cfg: dict) -> dict:
    """E13: thermal object classification on Teledyne FLIR ADAS v2 (8-bit thermal frames, gray replicated
    to 3 channels so ObjectCNN is unchanged). Arms differ only in train.object.init_from: random weights
    (scratch) vs our BDD100K RGB object CNN (finetune; its head is replaced because the class list differs).
    Every arm x seed is trained if missing (model selection on the video-grouped val split), then each test
    set is scored once: 'test' = official video_thermal_test (primary), 'test_images' = official
    images_thermal_val (second held-out set, present with flir.val_source train_videos). See e13_score_set
    for the metrics. Writes runs/E13/metrics.{json,md}, confusion_*.png and predictions_<set>.csv."""
    from rsa import evaluate, models
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    test_npz, test = load_thermal_split(cfg, 'test')
    if test is None:
        raise SystemExit(f"missing {cfg['paths']['cache']}/thermal_crops_test.npz: run `python main.py prep --which flir` first")
    device = models.get_device(cfg.get('device', 'auto'))
    trained = []
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            tcfg = object_train_cfg(cfg, arm, seed)
            run_dir = os.path.join(cfg['paths']['runs'], run_name(tcfg))
            weights = train_if_missing(tcfg, cfg, run_dir)
            with open(os.path.join(run_dir, 'meta.json')) as f:
                trained.append((arm['name'], seed, weights, run_dir, json.load(f)))
    counts_path = os.path.join(cfg['paths']['cache'], 'thermal_counts.json')
    data_counts = json.load(open(counts_path)) if os.path.exists(counts_path) else None
    classes = list(cfg['object']['classes'])
    data_rows = []
    for split in ('train', 'val', 'test', 'test_images'):
        c = (data_counts or {}).get(split)
        if c:
            data_rows.append({'split': split, 'folders': ' '.join(c.get('folders', [])), 'frames': c['n_images_in_split'],
                              'videos': c['n_videos'], **{cl: c['saved_counts'].get(cl, 0) for cl in classes},
                              'bg_hard': c['background_hard'], 'bg_random': c['background_random'],
                              'dropped_small': ' '.join(f'{k} {v}' for k, v in c['dropped_small'].items()),
                              'dropped_by_cap': ' '.join(f'{k} {v}' for k, v in c['dropped_by_cap'].items() if v) or '-',
                              'day_night_crops': ' '.join(f'{k} {v}' for k, v in sorted(c['daynight_crops'].items()))})
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'classes': classes, 'test_set': test_npz,
               'train_hardware': sorted({t[4].get('hardware', '') for t in trained}),
               'init': {f'{t[0]}_s{t[1]}': t[4].get('init') for t in trained}, 'data_counts': data_counts}
    sections = [('Data (FLIR ADAS v2 thermal crops, cache/thermal_counts.json)',
                 pd.DataFrame(data_rows) if data_rows else 'cache/thermal_counts.json not found')]
    block, sec = e13_score_set(cfg, 'test', test, trained, device, out_dir)
    metrics.update({k: block[k] for k in ('seed_summary', 'paired', 'domain_gap', 'daynight', 'low_support_classes')},
                   n_test=block['n'], test_class_counts=block['class_counts'], n_test_videos=block['n_videos'],
                   test_daynight_counts=block['daynight_counts'], runs=block['runs'])
    sections += sec
    img_npz, img = load_thermal_split(cfg, 'test_images')
    if img is not None:
        block2, sec2 = e13_score_set(cfg, 'test_images', img, trained, device, out_dir)
        metrics['test_images'] = {'test_set': img_npz, **block2}
        sections += sec2
    gc = (data_counts or {}).get('group_check', 'n/a')
    notes = [f"Splits (flir.val_source = {(data_counts or {}).get('val_source', '?')}): train / val are disjoint sets of "
             'images_thermal_train videos (model selection on val macro-F1); test = official video_thermal_test; '
             f'test_images = official images_thermal_val. No video is in two splits (group check: {gc}). Each test set is '
             'scored once, here; nothing is tuned on it.',
             'Both arms: same crops, epochs, batch, lr, class weights and normalization (thermal train statistics); only the '
             'initial weights differ. finetune copies every BDD tensor except the classifier head (class lists differ); '
             'see init in each run meta.json.',
             'The video test has almost no bicycles (FLIR counts: 113 boxes in the whole split) and its videos partly come '
             'from other cameras (index.json tags 50hfov / boson / adk), so read its bicycle F1 and macro-F1 with the '
             'support table; the image test (17 videos) is the better estimate for bicycle.']
    sections.append(('Notes', '\n'.join(f'- {n}' for n in notes)))
    evaluate.write_metrics(out_dir, metrics, sections)
    return metrics
