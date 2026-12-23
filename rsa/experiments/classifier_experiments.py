"""Object classifier experiments on BDD100K crops: E2 (dense MLP vs object CNN), E3 (augmentation), E5 (class
imbalance: val-tuned logit bias, focal loss, balanced sampler) and E6 (temperature scaling, calibration).

Classifier comparisons report mean +- std over the seeds of the config (MPS kernels are not bit-exact).
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
import pandas as pd

from rsa import pipeline
from rsa.experiments.common import object_train_cfg, pm, run_name, train_if_missing


def tusimple_box_set(cfg: dict):
    """Hand-labeled TuSimple boxes as classifier input (domain-transfer row of E2/E3).

    Returns None when paths.tusimple_boxes does not exist, else a dict with crops of the usable
    boxes, their labels, and labels of boxes that could not be cropped (unreadable image or
    degenerate box): those count as wrong predictions, never dropped. Labels outside
    object.classes (e.g. truck) are not scored and are counted in n_unscored.
    """
    from rsa import data
    path = cfg['paths'].get('tusimple_boxes')
    if not path or not os.path.exists(path):
        return None
    classes = list(cfg['object']['classes'])
    oc = cfg['object']
    gt = pd.read_csv(path)
    gt['image_id'] = gt['image_id'].astype(str)
    scored = gt[gt['label'].isin(classes)]
    crops, y_ok, y_fail = [], [], []
    for iid, g in scored.groupby('image_id', sort=True):
        img = cv2.imread(os.path.join(cfg['paths']['tusimple_root'], iid), cv2.IMREAD_COLOR)
        for r in g.itertuples():
            box = None if img is None else pipeline.clip_box(r.x, r.y, r.width, r.height, img.shape[1], img.shape[0])
            if box is None:
                y_fail.append(classes.index(r.label))
                continue
            crops.append(data.letterbox_crop(img, *box, size=int(oc.get('crop', 64)), pad=float(oc.get('pad', 0.10))))
            y_ok.append(classes.index(r.label))
    return {'x': np.stack(crops) if crops else np.zeros((0, 64, 64, 3), np.uint8),
            'y_ok': np.asarray(y_ok, np.int64), 'y_fail': np.asarray(y_fail, np.int64),
            'n_unscored': int(len(gt) - len(scored)), 'path': path}


def load_crops(cfg: dict, split: str) -> tuple[str, np.ndarray, np.ndarray]:
    """(npz path, x uint8 (N, 64, 64, 3), y int64) of cache/object_crops_<split>.npz (E2, E3, E5, E6)."""
    path = os.path.join(cfg['paths']['cache'], f'object_crops_{split}.npz')
    if not os.path.exists(path):
        raise SystemExit(f'missing {path}: run `python main.py prep` first')
    with np.load(path, allow_pickle=False) as z:
        return path, z['x'], z['y'].astype(np.int64)


def tusimple_transfer(classify, tus: dict, classes: list) -> tuple[dict, dict]:
    """Domain-transfer row of E2/E3/E5: one classifier on the TuSimple box set (tusimple_box_set).

    Boxes that could not be cropped count as wrong (-1 is never a correct class). The box set is highway
    traffic: almost only car and background (1 bus, 0 motorcycle), so 4-class macro-F1 would average in
    classes with no support; macro-F1 is over classes with >= 5 true boxes instead, plus their per-class F1.
    Returns (per-seed row columns, full record for metrics.json)."""
    from rsa import evaluate
    yp = classify(tus['x'])[0] if len(tus['x']) else np.zeros(0, np.int64)
    y_true = np.concatenate([tus['y_ok'], tus['y_fail']])
    y_hat = np.concatenate([yp, np.full(len(tus['y_fail']), -1)])
    mt = evaluate.classification_metrics(y_true, y_hat, classes)
    present = [c for i, c in enumerate(classes) if int((y_true == i).sum()) >= 5]
    row = {'tusimple_accuracy': mt['accuracy'],
           'tusimple_macro_f1': float(np.mean([mt['per_class'][c]['f1'] for c in present])),
           **{f'tusimple_f1_{c}': mt['per_class'][c]['f1'] for c in present}}
    return row, {**mt, 'n_failed_crops': int(len(tus['y_fail'])), 'n_unscored': tus['n_unscored']}


def run_classifier_exp(cfg: dict) -> dict:
    """E2 and E3: train each arm x seed if missing, score the fixed BDD test crops, mean +- std.

    Extra row: each trained model on the pseudo-labeled TuSimple boxes (domain transfer), if present.
    """
    from rsa import evaluate, models
    classes = list(cfg['object']['classes'])
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    test_npz, x_test, y_test = load_crops(cfg, 'test')
    tus = tusimple_box_set(cfg)
    device = models.get_device(cfg.get('device', 'auto'))
    per_run, rows = [], []
    for arm in cfg['arms']:
        for seed in cfg['seeds']:
            tcfg = object_train_cfg(cfg, arm, seed)
            run_dir = os.path.join(cfg['paths']['runs'], run_name(tcfg))
            weights = train_if_missing(tcfg, cfg, run_dir)
            classify = models.make_crop_classifier(weights, device, tcfg['model'])
            y_pred, _ = classify(x_test)
            met = evaluate.classification_metrics(y_test, y_pred, classes)
            evaluate.save_confusion(met['confusion'], classes,
                                    os.path.join(out_dir, f"confusion_{arm['name']}_s{seed}.png"),
                                    title=f"{arm['name']} seed {seed}")
            row = {'arm': arm['name'], 'seed': seed, 'accuracy': met['accuracy'], 'macro_f1': met['macro_f1'],
                   **{f'f1_{c}': met['per_class'][c]['f1'] for c in classes}}
            run_rec = {'arm': arm['name'], 'seed': seed, 'run_dir': run_dir, **met}
            if tus is not None:
                row_t, run_rec['tusimple_boxes'] = tusimple_transfer(classify, tus, classes)
                row.update(row_t)
            per_run.append(run_rec)
            rows.append({**row, 'curves': os.path.join(run_dir, 'curves.png')})
    runs = pd.DataFrame(rows)
    mets = ['accuracy', 'macro_f1'] + [f'f1_{c}' for c in classes]
    if tus is not None:
        mets += ['tusimple_accuracy', 'tusimple_macro_f1'] + sorted(
            c for c in rows[0] if c.startswith('tusimple_f1_'))
    seeds = {a['name']: {m: evaluate.seed_summary(runs.loc[runs.arm == a['name'], m]) for m in mets}
             for a in cfg['arms']}
    table = pd.DataFrame([{'arm': a, **{m: pm(s[m]) for m in mets if not m.startswith('tusimple')}}
                          for a, s in seeds.items()])
    if tus is not None:
        transfer = pd.DataFrame([{'arm': a, 'bdd_macro_f1': pm(s['macro_f1']),
                                  'tusimple_accuracy': pm(s['tusimple_accuracy']),
                                  'tusimple_macro_f1_present_classes': pm(s['tusimple_macro_f1']),
                                  **{m: pm(s[m]) for m in mets if m.startswith('tusimple_f1_')},
                                  'n_boxes': int(len(tus['y_ok']) + len(tus['y_fail']))} for a, s in seeds.items()])
        transfer_status = f"evaluated on {tus['path']}"
    else:
        transfer, transfer_status = 'skipped: no tusimple_boxes.csv', 'skipped: no tusimple_boxes.csv'
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'test_set': test_npz,
               'n_test': int(len(y_test)), 'test_class_counts': np.bincount(y_test, minlength=len(classes)).tolist(),
               'seed_summary': seeds, 'domain_transfer': transfer_status, 'runs': per_run}
    evaluate.write_metrics(out_dir, metrics, [('Mean +- std over seeds (BDD100K test crops)', table),
                                     ('Domain transfer: TuSimple boxes (PSEUDO-LABELS from a COCO detector, spot-checked; '
                                      'see annotations/tusimple_boxes_README.md)', transfer),
                                     ('Per seed (learning curves in each run folder)', runs)])
    return metrics


def run_e2(cfg: dict) -> dict:
    """E2: dense MLP vs object CNN (arms differ only in train.object.model)."""
    return run_classifier_exp(cfg)


def run_e3(cfg: dict) -> dict:
    """E3: object CNN without vs with affine augmentation (arms differ only in train.object.augment)."""
    return run_classifier_exp(cfg)


def run_e5(cfg: dict) -> dict:
    """E5: class imbalance in the object CNN (motorcycle precision). Arms change only the loss /
    sampler keys of train.object (loss, focal_gamma, class_weights, sampler, label_smoothing).

    An arm with `posthoc_of: <arm>` trains nothing: it takes that arm's checkpoints, tunes a
    per-class logit bias on VAL (rsa.training.fit_logit_bias -> bias.json next to best.pt) and
    scores test with the bias added. Test is never used for any choice. Same TuSimple transfer
    row as E2/E3. Writes runs/E5/metrics.{json,md} and confusion_<arm>_s<seed>.png.
    """
    from rsa import evaluate, models, training
    classes = list(cfg['object']['classes'])
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    test_npz, x_test, y_test = load_crops(cfg, 'test')
    val_npz = os.path.join(cfg['paths']['cache'], 'object_crops_val.npz')
    tus = tusimple_box_set(cfg)
    device = models.get_device(cfg.get('device', 'auto'))
    arms = {a['name']: a for a in cfg['arms']}
    per_run, rows, cms = [], [], {}
    for arm in cfg['arms']:
        base = arms[arm['posthoc_of']] if 'posthoc_of' in arm else arm
        for seed in cfg['seeds']:
            tcfg = object_train_cfg(cfg, {k: v for k, v in base.items() if k != 'posthoc_of'}, seed)
            run_dir = os.path.join(cfg['paths']['runs'], run_name(tcfg))
            weights = train_if_missing(tcfg, cfg, run_dir)
            bias = None
            if 'posthoc_of' in arm:
                bias = training.fit_logit_bias(weights, val_npz, device)  # VAL only
            classify = models.make_crop_classifier(weights, device, tcfg['model'],
                                                   logit_bias=None if bias is None else bias['bias'])
            met = evaluate.classification_metrics(y_test, classify(x_test)[0], classes)
            cms[(arm['name'], seed)] = np.asarray(met['confusion'])
            evaluate.save_confusion(met['confusion'], classes,
                                    os.path.join(out_dir, f"confusion_{arm['name']}_s{seed}.png"),
                                    title=f"{arm['name']} seed {seed}")
            pc = met['per_class']
            with open(os.path.join(run_dir, 'meta.json')) as f:
                train_sec = json.load(f).get('total_sec', np.nan)
            row = {'arm': arm['name'], 'seed': seed, 'accuracy': met['accuracy'], 'macro_f1': met['macro_f1'],
                   **{f'{m[0]}_{c}': pc[c][m] for c in classes for m in ('precision', 'recall', 'f1')},
                   'train_sec': 0.0 if bias is not None else train_sec}
            if bias is not None:
                row.update(val_f1_before=bias['val_macro_f1_before'], val_f1_after=bias['val_macro_f1_after'],
                           bias=' '.join(f'{b:+.1f}' for b in bias['bias']))
            run_rec = {'arm': arm['name'], 'seed': seed, 'run_dir': run_dir, 'logit_bias': bias, **met}
            if tus is not None:
                row_t, run_rec['tusimple_boxes'] = tusimple_transfer(classify, tus, classes)
                row.update(row_t)
            per_run.append(run_rec)
            rows.append(row)
    runs = pd.DataFrame(rows)
    num = [c for c in runs.columns if c not in ('arm', 'seed', 'bias') and pd.api.types.is_numeric_dtype(runs[c])]
    seeds = {a: {m: evaluate.seed_summary(runs.loc[runs.arm == a, m].dropna()) for m in num} for a in arms}
    main_cols = ['accuracy', 'macro_f1', 'p_motorcycle', 'r_motorcycle', 'f_motorcycle',
                 'p_bus', 'r_bus', 'f_bus', 'f_background', 'f_car']
    table = pd.DataFrame([{'arm': a, **{m: pm(s[m]) for m in main_cols},
                           'train_min_per_seed': f"{s['train_sec']['mean'] / 60:.1f}"} for a, s in seeds.items()])
    if tus is not None:
        transfer = pd.DataFrame([{'arm': a, 'bdd_macro_f1': pm(s['macro_f1']),
                                  'tusimple_accuracy': pm(s['tusimple_accuracy']),
                                  'tusimple_macro_f1_present_classes': pm(s['tusimple_macro_f1']),
                                  **{m: pm(s[m]) for m in num if m.startswith('tusimple_f1_')},
                                  'n_boxes': int(len(tus['y_ok']) + len(tus['y_fail']))} for a, s in seeds.items()])
    else:
        transfer = 'skipped: no tusimple_boxes.csv'
    conf_txt = []
    for a in arms:                                           # confusion summed over seeds
        cm = sum(cms[(a, s)] for s in cfg['seeds'])
        df = pd.DataFrame(cm, columns=[f'pred_{c}' for c in classes])
        df.insert(0, 'true', classes)
        conf_txt.append(f"### {a} (sum over {len(cfg['seeds'])} seeds; rows true, cols predicted)\n\n"
                        + evaluate.write_markdown_table(df))
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'test_set': test_npz,
               'n_test': int(len(y_test)), 'test_class_counts': np.bincount(y_test, minlength=len(classes)).tolist(),
               'seed_summary': seeds, 'runs': per_run}
    evaluate.write_metrics(out_dir, metrics, [
        ('Mean +- std over seeds (BDD100K test crops; p/r/f = precision/recall/F1)', table),
        ('Domain transfer: TuSimple boxes (PSEUDO-LABELS from a COCO detector, spot-checked; '
         'see annotations/tusimple_boxes_README.md)', transfer),
        ('Confusion matrices (BDD100K test)', '\n\n'.join(conf_txt)),
        ('Per seed (post-hoc arms: logit bias tuned on VAL; bias order = classes)', runs)])
    return metrics


def run_e6(cfg: dict) -> dict:
    """E6: confidence calibration of the default object CNN (E3 no-aug checkpoints, 3 seeds).

    Nothing is trained. Per seed the BDD100K TEST logits z are computed once; arms differ only in
    how they become probabilities: baseline softmax(z), baseline_bias softmax(z + b) with the
    E5 VAL-tuned bias (bias.json, reused when present), baseline_bias_temp softmax((z + b) / T)
    with T fitted on VAL NLL after the bias (temperature.json, rsa.training.fit_temperature_file).
    Metrics (rsa.confidence_calibration): accuracy, macro-F1, ECE / MCE (equal-width bins on max-prob),
    NLL, Brier, plus reliability diagrams. Writes runs/E6/metrics.{json,md} and reliability_*.png.
    """
    from rsa import confidence_calibration as cal
    from rsa import evaluate, models, training
    classes = list(cfg['object']['classes'])
    ccfg = cfg.get('calibration', {})
    n_bins = int(ccfg.get('n_bins', 15))
    out_dir = os.path.join(cfg['paths']['runs'], cfg['name'])
    os.makedirs(out_dir, exist_ok=True)
    test_npz, x_test, y_test = load_crops(cfg, 'test')
    val_npz = os.path.join(cfg['paths']['cache'], 'object_crops_val.npz')
    device = models.get_device(cfg.get('device', 'auto'))
    rows, per_run, pooled = [], [], {a['name']: ([], []) for a in cfg['arms']}
    for seed in cfg['seeds']:
        tcfg = object_train_cfg(cfg, {}, seed)               # E3 noaug baseline checkpoint
        run_dir = os.path.join(cfg['paths']['runs'], run_name(tcfg))
        weights = train_if_missing(tcfg, cfg, run_dir)
        if not os.path.exists(os.path.join(run_dir, 'bias.json')):
            training.fit_logit_bias(weights, val_npz, device)    # VAL only (same as E5)
        bias = models.load_logit_bias(weights, 'auto')
        t_path = os.path.join(run_dir, 'temperature.json')
        if ccfg.get('refit_temperature', False) or not os.path.exists(t_path):
            training.fit_temperature_file(weights, val_npz, device, logit_bias='auto')  # VAL only
        with open(t_path) as f:
            tinfo = json.load(f)
        temp = models.load_temperature(weights, 'auto', bias)
        if temp is None:
            raise SystemExit(f'{t_path} does not match the bias in use; set calibration.refit_temperature: true')
        model, _ = models.load_checkpoint(weights, device)
        z_test = models.predict_logits(model, x_test, device).astype(np.float64)
        arm_pred = {}
        for arm in cfg['arms']:
            logits = z_test + bias if arm.get('logit_bias') else z_test
            t = temp if arm.get('temperature') else 1.0
            rep = cal.calibration_report(logits, y_test, t, n_bins)
            p = cal.softmax(logits, t)
            pred, conf = p.argmax(1), p.max(1)
            arm_pred[arm['name']] = pred
            met = evaluate.classification_metrics(y_test, pred, classes)
            rows.append({'arm': arm['name'], 'seed': seed, 'accuracy': met['accuracy'], 'macro_f1': met['macro_f1'],
                         **{k: rep[k] for k in ('ece', 'mce', 'nll', 'brier', 'mean_confidence')},
                         'temperature': t})
            pooled[arm['name']][0].append(conf)
            pooled[arm['name']][1].append((pred == y_test).astype(int))
            cal.reliability_diagram(conf, pred == y_test, os.path.join(out_dir, f"reliability_{arm['name']}_s{seed}.png"),
                                    f"{arm['name']} seed {seed}", n_bins)
        # T > 0 never changes argmax: the +T arm must predict exactly what the +bias arm predicts
        for arm in cfg['arms']:
            if arm.get('temperature'):
                twin = next(a['name'] for a in cfg['arms'] if a.get('logit_bias') == arm.get('logit_bias')
                            and not a.get('temperature'))
                assert np.array_equal(arm_pred[arm['name']], arm_pred[twin]), 'temperature changed argmax'
        # the deployed path (make_crop_classifier with both 'auto') reproduces the +bias+T scores
        clf = models.make_crop_classifier(weights, device, tcfg['model'], logit_bias='auto', temperature='auto')
        lab, sc = clf(x_test[:512])
        ref = cal.softmax(z_test[:512] + bias, temp)
        assert np.array_equal(lab, ref.argmax(1)) and np.allclose(sc, ref.max(1), atol=1e-4)
        per_run.append({'seed': seed, 'run_dir': run_dir, 'logit_bias': bias.tolist(), 'temperature': tinfo})
    runs = pd.DataFrame(rows)
    cols = ['accuracy', 'macro_f1', 'ece', 'mce', 'nll', 'brier', 'mean_confidence', 'temperature']
    seeds = {a['name']: {m: evaluate.seed_summary(runs.loc[runs.arm == a['name'], m]) for m in cols} for a in cfg['arms']}
    table = pd.DataFrame([{'arm': a, **{m: pm(s[m]) for m in cols}} for a, s in seeds.items()])
    figs = []
    for a, (confs, corrs) in pooled.items():
        fn = f'reliability_{a}_pooled.png'
        cal.reliability_diagram(np.concatenate(confs), np.concatenate(corrs), os.path.join(out_dir, fn),
                                f'{a} (3 seeds pooled)', n_bins)
        figs.append(f'- {a}: `{fn}` (per seed: `reliability_{a}_s<seed>.png`)')
    sb, st = seeds['baseline_bias'], seeds['baseline_bias_temp']
    t_vals = ', '.join(f"s{r['seed']} {r['temperature']['temperature']:.3f}" for r in per_run)
    defs = (f'ECE: {n_bins} equal-width bins on the max softmax probability (conf); bin m holds conf in '
            f'((m-1)/{n_bins}, m/{n_bins}]. ECE = sum_m |B_m|/N * |acc(B_m) - conf(B_m)|, acc = fraction of '
            'argmax predictions that are correct, conf = mean max-prob in the bin. MCE = max of the same gap over '
            'non-empty bins. NLL = mean -ln p(true class). Brier = mean over crops of sum_k (p_k - 1[y=k])^2 '
            '(multiclass, range 0..2). Reliability curves come from sklearn.calibration.calibration_curve '
            '(strategy=uniform, same bin edges) with correctness as the binary target (top-label calibration). '
            'T is fitted on VAL only (bounded 1-D minimization of NLL over log T); test is never used for a choice. '
            'Vector / matrix scaling was not done: they change argmax and would interfere with the macro-F1 tuned bias.')
    note = (f"The GUI score is the max softmax probability. With the E5 bias alone it averages "
            f"{sb['mean_confidence']['mean']:.3f} on test while accuracy is {sb['accuracy']['mean']:.3f} "
            f"(ECE {sb['ece']['mean']:.3f}). The app and `main.py predict` now load the checkpoint with "
            f"logit_bias='auto' and temperature='auto', i.e. score = max softmax((z + b) / T) with T = {t_vals}. "
            f"That score averages {st['mean_confidence']['mean']:.3f} at accuracy {st['accuracy']['mean']:.3f} "
            f"(ECE {st['ece']['mean']:.3f}): read it as an estimate of P(label correct) on BDD100K-like crops. "
            'Labels are identical to the bias-only model. The calibration is fitted in-domain (BDD100K val); '
            'on other cameras (TuSimple, phone photos) it is not guaranteed.')
    metrics = {'name': cfg['name'], 'hardware': evaluate.hardware_string(), 'test_set': test_npz,
               'n_test': int(len(y_test)), 'n_bins': n_bins, 'seed_summary': seeds, 'runs': per_run}
    evaluate.write_metrics(out_dir, metrics, [
        ('Mean +- std over seeds (BDD100K test crops, top-label calibration)', table),
        ('Definitions', defs),
        ('Reliability diagrams', '\n'.join(figs)),
        ('What the GUI score now means', note),
        ('Per seed', runs)])
    return metrics
