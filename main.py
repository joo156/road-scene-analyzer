"""Road Scene Analyzer command line: prep, train, tune, exp-preproc, predict, evaluate, video, video-stats, exp,
pick-points, demo.

Thin argparse layer. The experiment runners live in rsa/experiments/ (E1, E1b, E1c, E12 and the validation tuning
in lane_experiments.py; E2, E3, E5, E6 in classifier_experiments.py; E4 in sign_experiments.py; E13 in
thermal_experiment.py); E7 to E11 are in their own modules (rsa.lane_departure, rsa.distance, rsa.gradcam,
rsa.optical_flow, rsa.own_footage). The per-image work is in rsa.pipeline. Every number an experiment reports is
written to runs/<name>/metrics.json and metrics.md, so each table in the report traces back to one config file and
one run folder.

Examples:
  python main.py prep
  python main.py train configs/E2.yaml --model object_cnn --seed 0
  python main.py predict --config configs/demo.yaml --images samples --boxes samples/boxes.csv --out runs/predict_x
  python main.py tune configs/E1.yaml
  python main.py exp configs/E1.yaml
  python main.py demo
"""
from __future__ import annotations

import argparse
import json
import logging
import os

import cv2
import pandas as pd
import yaml

from rsa import pipeline
from rsa.experiments.classifier_experiments import run_e2, run_e3, run_e5, run_e6
from rsa.experiments.common import (
    build_seams, list_images, load_camera, load_refs, object_train_cfg, run_name, train_if_missing,
)
from rsa.experiments.lane_experiments import (
    run_e1, run_e12, run_e1b, run_preproc, run_tune, run_tune_e12, run_tune_e1b, run_tune_e1c,
)
from rsa.experiments.sign_experiments import run_e4
from rsa.experiments.thermal_experiment import run_e13
from rsa.pipeline import cfg_set


# ---------------------------------------------------------------- subcommands

def cmd_prep(args):
    """Read raw datasets once, write fixed split files and the .npz caches.
    --which flir (thermal, E13) reads configs/E13.yaml unless --config is given; 'all' = tusimple + bdd."""
    from rsa import data
    cfg = pipeline.load_config(args.config or ('configs/E13.yaml' if args.which == 'flir' else 'configs/E1.yaml'))
    if args.which in ('all', 'tusimple'):
        data.prep_tusimple(cfg)
    if args.which in ('all', 'bdd'):
        data.prep_bdd(cfg)
    if args.which == 'flir':
        counts = data.prep_flir(cfg)
        print(json.dumps({s: counts[s]['saved_counts'] for s in ('train', 'val', 'test')}, indent=1))


def cmd_train(args):
    """Train one train block of a config (or all blocks) into runs/<run_name>."""
    cfg = pipeline.load_config(args.config)
    blocks = cfg['train']
    if args.model:
        # A block key ('object', 'lane_cnn') or a model name ('dense', 'object_cnn').
        if args.model in blocks:
            selected = {args.model: dict(blocks[args.model])}
        else:
            key = next((k for k, b in blocks.items() if b['model'] == args.model), 'object')
            selected = {key: {**blocks[key], 'model': args.model}}
    else:
        selected = {k: dict(b) for k, b in blocks.items()}
    if getattr(args, 'arm', None):
        # One arm of the config (its overrides of train.object, e.g. E13 --arm finetune): exactly the run
        # that `exp` would train for this arm and seed, so exp reuses it afterwards.
        arm = next((a for a in cfg.get('arms', []) if a.get('name') == args.arm), None)
        if arm is None:
            raise SystemExit(f"arm {args.arm!r} not in {[a.get('name') for a in cfg.get('arms', [])]}")
        for seed in ([args.seed] if args.seed is not None else cfg.get('seeds', [0])):
            tcfg = object_train_cfg(cfg, arm, seed)
            train_if_missing(tcfg, cfg, os.path.join(cfg['paths']['runs'], run_name(tcfg)))
        return
    for key, tcfg in selected.items():
        if args.seed is not None:
            tcfg['seed'] = args.seed
        if tcfg['model'] != 'lane_cnn':
            tcfg.setdefault('classes', list(cfg['object']['classes']))
        tcfg.setdefault('device', cfg.get('device', 'auto'))
        train_if_missing(tcfg, cfg, os.path.join(cfg['paths']['runs'], run_name(tcfg)))


def cmd_predict(args):
    """Images + boxes.csv -> overlays, top views, geometry JSON, predictions.csv in --out."""
    cfg = pipeline.load_config(args.config)
    predict(cfg, args.images, args.boxes, args.out, args.lane_weights, args.object_weights,
            args.object_model, args.refs, args.stub)


def predict(cfg, images, boxes_csv, out_dir, lane_weights=None, object_weights=None,
            object_model=None, refs_dir=None, allow_stub=False):
    """Shared by predict and demo."""
    paths = list_images(images)
    if not paths:
        raise SystemExit(f'no images found in {images}')
    boxes = pd.read_csv(boxes_csv) if boxes_csv else pd.DataFrame(columns=pipeline.BOX_COLS)
    root = images[0] if len(images) == 1 and os.path.isdir(images[0]) else None
    score, classify = build_seams(cfg, lane_weights, object_weights, object_model, allow_stub)
    summary = pipeline.predict_images(paths, boxes, load_camera(cfg), cfg, out_dir, images_root=root,
                                      score_patches=score, classify_crops=classify,
                                      refs=load_refs(cfg, refs_dir))
    print(summary.to_string(index=False) if len(summary) else 'no images processed')
    print(f'outputs in {out_dir}')


def cmd_evaluate(args):
    """Join predictions.csv with ground-truth boxes on (image_id,x,y,width,height) and score them.

    Failed or unclassified boxes count as wrong (fair evaluation: nothing is dropped).
    """
    from rsa import evaluate
    cfg = pipeline.load_config(args.config)
    classes = list(cfg['object']['classes'])
    pred = pd.read_csv(args.pred)
    gt = pd.read_csv(args.gt)
    for d in (pred, gt):
        d['image_id'] = d['image_id'].astype(str)
    m = gt.merge(pred, on=pipeline.BOX_COLS, how='left')
    idx = {c: i for i, c in enumerate(classes)}
    y_true = m[args.label_col].map(idx)
    keep = y_true.notna()  # gt rows with a label outside CLASSES (e.g. truck) are not scored
    y_pred = m['predicted_class'].map(idx).fillna(-1)  # -1: failed / missing, never a correct class
    met = evaluate.classification_metrics(y_true[keep].astype(int), y_pred[keep].astype(int), classes)
    met.update(name='evaluate', n_unscored_gt=int((~keep).sum()),
               n_failed_or_missing=int((y_pred[keep] < 0).sum()), hardware=evaluate.hardware_string())
    out_dir = os.path.dirname(os.path.abspath(args.pred))
    evaluate.save_confusion(met['confusion'], classes, os.path.join(out_dir, 'confusion.png'))
    evaluate.write_metrics(out_dir, met, [('Classification', pd.DataFrame([{k: met[k] for k in ('n', 'accuracy', 'macro_f1')}]))])


def cmd_exp(args):
    """Run one experiment end to end, dispatching on cfg['name']."""
    cfg = pipeline.load_config(args.config)
    runners = {'E1': run_e1, 'E1b': run_e1b, 'E1c': run_e1b, 'E12': run_e12, 'E2': run_e2, 'E3': run_e3, 'E4': run_e4, 'E5': run_e5, 'E6': run_e6,
               'E13': run_e13}
    if cfg.get('name') in ('E7', 'E8', 'E9', 'E10', 'E11'):  # phase 3 modules, imported lazily
        from rsa import distance, lane_departure
        runners.update({'E7': lane_departure.run_e7, 'E8': distance.run_e8})
        if cfg['name'] == 'E9':
            from rsa import gradcam
            runners['E9'] = gradcam.run_e9
        if cfg['name'] == 'E10':
            from rsa import optical_flow
            runners['E10'] = optical_flow.run_e10
        if cfg['name'] == 'E11':
            from rsa import own_footage
            runners['E11'] = own_footage.run_e11
    if cfg.get('name') not in runners:
        raise SystemExit(f"cfg name {cfg.get('name')!r} is not one of {sorted(runners)}")
    if cfg['name'] in ('E1', 'E1b', 'E1c', 'E12'):
        runners[cfg['name']](cfg, allow_untuned=args.allow_untuned)
    else:
        runners[cfg['name']](cfg)


def cmd_video(args):
    """Video file or frame folder -> annotated mp4 with lanes, tracked objects and the lane-departure readout."""
    from rsa import video
    cfg = pipeline.load_config(args.config)
    summary = video.run_video(cfg, args.src, args.out, propose_every=args.every, max_frames=args.max_frames,
                              proposer=args.proposer)
    print(json.dumps({k: summary[k] for k in ('out_path', 'tracks_csv', 'frames_csv', 'ms_per_frame') if k in summary},
                     indent=1))


def cmd_video_stats(args):
    """Reproduce the reported video numbers: proxy tracking stats (28 rule-chosen test clips) and the runtime table."""
    from rsa import video
    cfg = pipeline.load_config(args.config)
    print(json.dumps(video.run_proxy(cfg, propose_every=1, write_video=False), indent=1, default=str)[:2000])
    print(video.benchmark(cfg))


def cmd_tune(args):
    """Tune lane thresholds on the validation split; writes runs/<name>/tuned.yaml.
    --steps 45 tunes only the E1b knobs (quadratic guards, temporal filter) on top of the config's values;
    --steps 6 the E1c lane-change knobs of the temporal tracker. An E12 config tunes the Hough knobs."""
    cfg = pipeline.load_config(args.config)
    steps = getattr(args, 'steps', '123') or '123'
    if cfg.get('name') == 'E12':
        run_tune_e12(cfg)
    elif steps == '6':
        run_tune_e1c(cfg)
    elif set(steps) <= set('45'):
        run_tune_e1b(cfg)
    else:
        run_tune(cfg)


def cmd_preproc(args):
    """Compare gray/hsv x gaussian/bilateral candidates on the validation split."""
    run_preproc(pipeline.load_config(args.config))


def cmd_pick_points(args):
    """Click 4 road-plane points (TL, TR, BR, BL) once per camera; save a camera YAML."""
    import matplotlib.pyplot as plt  # needs an interactive backend (not Agg)
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f'cannot read {args.image}')
    h, w = img.shape[:2]
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('click 4 road points: top-left, top-right, bottom-right, bottom-left')
    pts = plt.ginput(4, timeout=0)
    plt.close()
    if len(pts) != 4:
        raise SystemExit('need exactly 4 clicks')
    tw, th = args.topview_wh
    cam = {'src': [[round(x, 1), round(y, 1)] for x, y in pts],
           'dst': [[0, 0], [tw, 0], [tw, th], [0, th]], 'topview_wh': [tw, th], 'image_wh': [w, h]}
    with open(args.out, 'w') as f:
        f.write(f'# Picked manually with `python main.py pick-points {args.image}` (plt.ginput).\n'
                '# Order: TL, TR, BR, BL in image px. Top-view scale is arbitrary.\n')
        yaml.safe_dump(cam, f, default_flow_style=None, sort_keys=False)
    print(yaml.safe_dump(cam, default_flow_style=None, sort_keys=False))
    print(f'saved {args.out}')


def cmd_demo(args):
    """One-command end-to-end example on the bundled samples/ images."""
    cfg = pipeline.load_config(args.config)
    d = cfg['demo']
    if not os.path.isdir(d['images']) or not os.path.exists(d['boxes']):
        raise SystemExit(f"demo needs {d['images']}/ and {d['boxes']}: run `python tools/demo/make_samples.py`")
    if not list_images([d['images']]):
        # samples/road_0*.jpg are real TuSimple frames that come with the repository; this only happens if they were
        # removed or the config points to another folder.
        raise SystemExit(
            f"demo: no images in {d['images']}/ (the 3 TuSimple sample frames of the repository are missing; "
            f"`git checkout samples/` restores them, and samples/README.md lists their image ids). Or write synthetic "
            f"placeholders with `.venv/bin/python tools/demo/make_samples.py` and run the demo again (it also rewrites "
            f"samples/boxes.csv), or run on your own photos with "
            f"`python main.py predict --config {args.config} --images <folder> --out <dir>` "
            f"(add --boxes <csv> with image_id,x,y,width,height to classify vehicles).")
    if args.stub:
        # Force the dummy seams even if weights exist (the fresh-clone path).
        cfg = cfg_set(cfg_set(cfg, 'paths.lane_weights', ''), 'paths.object_weights', '')
    # Stubs are allowed: the demo must run before any model is trained.
    predict(cfg, [d['images']], d['boxes'], d['out'], object_model=d.get('object_model'),
            refs_dir=d.get('refs', 'annotations/ref_signs/demo'), allow_stub=True)


# ---------------------------------------------------------------- argparse

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description='Road Scene Analyzer (CSE 353)')
    sub = ap.add_subparsers(dest='cmd', required=True)

    s = sub.add_parser('prep', help='read datasets once, write splits/ and cache/*.npz')
    s.add_argument('--config', default=None, help='default configs/E1.yaml (configs/E13.yaml for --which flir)')
    s.add_argument('--which', choices=['all', 'tusimple', 'bdd', 'flir'], default='all')
    s.set_defaults(func=cmd_prep)

    s = sub.add_parser('train', help='train the models of a config into runs/')
    s.add_argument('config')
    s.add_argument('--model', help='train block key or model name (lane_cnn, object_cnn, dense)')
    s.add_argument('--seed', type=int)
    s.add_argument('--arm', help='train one arm of the config (train.object + that arm), e.g. E13 --arm finetune; '
                                 'all seeds of the config unless --seed')
    s.set_defaults(func=cmd_train)

    s = sub.add_parser('predict', help='images + boxes.csv -> overlay, top view, CSV, geometry JSON')
    s.add_argument('--config', required=True)
    s.add_argument('--images', nargs='+', required=True, help='image files or one folder')
    s.add_argument('--boxes', help='CSV with image_id,x,y,width,height')
    s.add_argument('--out', required=True)
    s.add_argument('--lane-weights')
    s.add_argument('--object-weights')
    s.add_argument('--object-model', help='architecture check for the object weights')
    s.add_argument('--refs', help='folder of reference sign images')
    s.add_argument('--stub', action='store_true', help='use dummy seams when weights are missing')
    s.set_defaults(func=cmd_predict)

    s = sub.add_parser('evaluate', help='score predictions.csv against ground-truth boxes')
    s.add_argument('--pred', required=True)
    s.add_argument('--gt', default='annotations/tusimple_boxes.csv')
    s.add_argument('--label-col', default='label')
    s.add_argument('--config', default='configs/E1.yaml')
    s.set_defaults(func=cmd_evaluate)

    s = sub.add_parser('video', help='video file or frame folder -> annotated mp4 with tracks and lane departure')
    s.add_argument('src')
    s.add_argument('--out', required=True)
    s.add_argument('--config', default='configs/E7.yaml')
    s.add_argument('--every', type=int, default=None, help='run the object proposer every N frames (default 5)')
    s.add_argument('--max-frames', type=int, default=None)
    s.add_argument('--proposer', choices=['detector', 'sliding'], default=None)
    s.set_defaults(func=cmd_video)

    s = sub.add_parser('video-stats', help='proxy tracking stats and runtime table reported for video mode')
    s.add_argument('--config', default='configs/E7.yaml')
    s.set_defaults(func=cmd_video_stats)

    s = sub.add_parser('exp', help='run one experiment end to end (E1..E13)')
    s.add_argument('config')
    s.add_argument('--allow-untuned', action='store_true',
                   help='E1 only: run on test without runs/<name>/tuned.yaml (result marked UNTUNED)')
    s.set_defaults(func=cmd_exp)

    s = sub.add_parser('tune', help='tune lane thresholds on the TuSimple validation split')
    s.add_argument('config')
    s.add_argument('--steps', default='123',
                   help="'123' (default): fit, patch threshold, soft knobs; '45': E1b quadratic guards and "
                        "temporal filter, on top of the values already in the config; '6': E1c lane-change "
                        'knobs of the temporal tracker')
    s.set_defaults(func=cmd_tune)

    s = sub.add_parser('exp-preproc', help='gray/hsv x gaussian/bilateral comparison on validation')
    s.add_argument('config')
    s.set_defaults(func=cmd_preproc)

    s = sub.add_parser('pick-points', help='click 4 road points and save a camera YAML')
    s.add_argument('image')
    s.add_argument('--out', required=True)
    s.add_argument('--topview-wh', type=int, nargs=2, default=[640, 720])
    s.set_defaults(func=cmd_pick_points)

    s = sub.add_parser('demo', help='end-to-end example on samples/')
    s.add_argument('--config', default='configs/demo.yaml')
    s.add_argument('--stub', action='store_true', help='use the dummy seams even if weights exist')
    s.set_defaults(func=cmd_demo)
    return ap


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
