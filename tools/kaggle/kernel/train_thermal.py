"""Kaggle script kernel for E13 (thermal object classification on Teledyne FLIR ADAS v2).

Inputs (Kaggle "dataset_sources" in kernel-metadata.json):
  <user>/rsa-code-bundle                          rsa_bundle.zip from tools/kaggle/make_bundle.py (private)
  samdazel/teledyne-flir-adas-thermal-dataset-v2  FLIR_ADAS_v2/{images_thermal_train,images_thermal_val,video_thermal_test}
Steps (each one logged to stdout and to <work>/logs/):
  1. find and unpack the code bundle into <work>/rsa; print python / torch / numpy / CUDA / GPU versions;
     a CUDA smoke test decides GPU or CPU (a GPU the installed torch cannot drive falls back to CPU, loudly)
  2. a fast subset of the unit tests (pytest; GUI tests skip without gradio); stop on failure
  3. link the FLIR root to <work>/rsa/data/flir/FLIR_ADAS_v2 (= paths.flir in configs/E13.yaml, unchanged)
  4. restore finished runs from a previous results zip found in the inputs (resume), then
     `main.py prep --which flir`, one `main.py train configs/E13.yaml --arm A --seed S` per missing run
     (time budget checked between runs; the results zip is refreshed after each run), `main.py exp configs/E13.yaml`
  5. check every best.pt loads with torch.load(weights_only=True) and holds only plain types
  6. zip runs/E13, runs/thermal_*, splits/flir_*.txt, cache/thermal_counts.json and logs into
     <work>/rsa_thermal_results.zip (no caches, no frames) and print a summary
Local dry run (CPU, synthetic FLIR tree):
  python tools/kaggle/kernel/train_thermal.py --bundle dist/kaggle/rsa-code-bundle/rsa_bundle.zip \
      --flir /path/to/fake/FLIR_ADAS_v2 --work /tmp/work --quick
Only the standard library is used here; the project code runs in subprocesses with the bundle as cwd.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

T0 = time.time()
ARMS = ['scratch', 'finetune']
RESULTS = 'rsa_thermal_results.zip'
TEST_SUBSET = ['tests/unit/test_thermal.py', 'tests/unit/test_models_and_training.py', 'tests/unit/test_data.py',
               'tests/unit/test_evaluate.py']


def say(msg):
    print(f'[{(time.time() - T0) / 60:6.1f} min] {msg}', flush=True)


def run(cmd, cwd, log_name, env=None, check=True):
    """Run a command, stream its output, keep a copy in <work>/logs/<log_name>.log. Returns the exit code."""
    os.makedirs(LOG_DIR, exist_ok=True)
    shown = ' '.join(c.splitlines()[0] + (' ...' if '\n' in c else '') for c in cmd)
    say('$ ' + shown)
    with open(os.path.join(LOG_DIR, f'{log_name}.log'), 'w') as log:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
        p.wait()
    if check and p.returncode != 0:
        raise SystemExit(f'step {log_name} failed with exit code {p.returncode} (log: {LOG_DIR}/{log_name}.log)')
    return p.returncode


def find_bundle(explicit):
    """Path of rsa_bundle.zip or of an already extracted rsa_bundle/ folder (holding main.py)."""
    if explicit:
        return explicit
    hits = glob.glob('/kaggle/input/**/rsa_bundle.zip', recursive=True)
    hits += [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/rsa_bundle/main.py', recursive=True)]
    hits += [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/main.py', recursive=True)
             if os.path.exists(os.path.join(os.path.dirname(p), 'rsa', 'data.py'))]
    if not hits:
        raise SystemExit('code bundle not found under /kaggle/input: attach the <user>/rsa-code-bundle dataset')
    return hits[0]


def unpack_bundle(src, dest):
    """Copy the bundle (zip or folder) to dest (fresh)."""
    if os.path.exists(dest):
        shutil.rmtree(dest)
    if src.endswith('.zip'):
        tmp = dest + '_unzip'
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        inner = os.path.join(tmp, 'rsa_bundle')
        shutil.move(inner if os.path.isdir(inner) else tmp, dest)
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        shutil.copytree(src, dest)
    if not os.path.exists(os.path.join(dest, 'main.py')):
        raise SystemExit(f'{src} does not contain main.py')


def find_flir(explicit):
    """Folder holding images_thermal_train/ and video_thermal_test/ (Kaggle: .../FLIR_ADAS_v2)."""
    if explicit:
        return os.path.abspath(explicit)
    for p in sorted(glob.glob('/kaggle/input/**/images_thermal_train', recursive=True), key=len):
        root = os.path.dirname(p)
        if os.path.isdir(os.path.join(root, 'video_thermal_test')):
            return root
    raise SystemExit('FLIR ADAS v2 not found under /kaggle/input: attach samdazel/teledyne-flir-adas-thermal-dataset-v2')


def gpu_check(cwd):
    """Versions plus a real CUDA op in a subprocess -> env for the next steps (CPU fallback if CUDA fails)."""
    code = ('import sys, platform, numpy, torch, cv2, sklearn, pandas\n'
            'print("python", platform.python_version(), "| torch", torch.__version__, "| numpy", numpy.__version__,'
            ' "| cv2", cv2.__version__, "| sklearn", sklearn.__version__, "| pandas", pandas.__version__)\n'
            'print("cuda available", torch.cuda.is_available(), "| torch cuda", torch.version.cuda)\n'
            'if torch.cuda.is_available():\n'
            '    print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))\n'
            '    x = torch.randn(8, 3, 64, 64, device="cuda")\n'
            '    y = torch.nn.Conv2d(3, 8, 3).cuda()(x).sum().item()\n'
            '    print("cuda conv ok")\n')
    env = dict(os.environ)
    rc = run([sys.executable, '-c', code], cwd, 'versions', env=env, check=False)
    if rc != 0:
        say('WARNING: CUDA smoke test failed: training falls back to CPU (much slower). Check the log above.')
        env['CUDA_VISIBLE_DEVICES'] = ''
        run([sys.executable, '-c', 'import torch; print("cpu fallback, cuda available:", torch.cuda.is_available())'],
            cwd, 'versions_cpu', env=env)
    return env


def restore_previous(work_rsa, extra):
    """Resume: unzip runs/thermal_* from earlier results zips (inputs or --resume) into the fresh code copy.
    train_if_missing then reuses every finished run (it refuses runs trained with other settings)."""
    zips = list(extra or []) + [p for p in glob.glob('/kaggle/input/**/' + RESULTS, recursive=True)]
    n = 0
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for name in z.namelist():
                if name.startswith('runs/thermal_') and not name.endswith('/'):
                    z.extract(name, work_rsa)
                    n += 1
        say(f'restored {n} files from {zp}')
    return n


def quick_config(work_rsa, epochs, seeds):
    """--quick: shrink epochs and seeds in the WORKING COPY of configs/E13.yaml (never in the repo)."""
    import re
    p = os.path.join(work_rsa, 'configs', 'E13.yaml')
    s = open(p).read()
    s = re.sub(r'epochs: \d+', f'epochs: {epochs}', s)
    s = re.sub(r'^seeds: .*$', f'seeds: {json.dumps(seeds)}', s, flags=re.M)
    open(p, 'w').write(s)
    say(f'QUICK MODE: epochs {epochs}, seeds {seeds} (working copy only)')


def config_seeds(work_rsa):
    import re
    s = open(os.path.join(work_rsa, 'configs', 'E13.yaml')).read()
    return json.loads(re.search(r'^seeds: (.*)$', s, flags=re.M).group(1))


def run_finished(work_rsa, arm, seed):
    d = os.path.join(work_rsa, 'runs', f'thermal_{arm}_s{seed}')
    return os.path.exists(os.path.join(d, 'best.pt')) and os.path.exists(os.path.join(d, 'meta.json'))


def check_checkpoints(work_rsa, env):
    """Every thermal best.pt must load with weights_only=True and hold only plain types, so it loads with
    the older torch 2.2.2 at home too. Also writes best_state.npz + best_meta.json per run: if the laptop's torch
    ever cannot open a best.pt written by Kaggle's newer torch, rsa.thermal.rebuild_checkpoint_from_npz recreates it."""
    code = ('import glob, torch, sys\n'
            'from rsa import thermal\n'
            'ok = (torch.Tensor, str, int, float, bool, type(None))\n'
            'def plain(v):\n'
            '    if isinstance(v, dict): return all(isinstance(k, str) and plain(x) for k, x in v.items())\n'
            '    if isinstance(v, (list, tuple)): return all(plain(x) for x in v)\n'
            '    return isinstance(v, ok)\n'
            'bad = 0\n'
            'for p in sorted(glob.glob("runs/thermal_*/best.pt")):\n'
            '    c = torch.load(p, map_location="cpu", weights_only=True)\n'
            '    good = plain(c) and all(t.dtype in (torch.float32, torch.int64) for t in c["state_dict"].values())\n'
            '    bad += not good\n'
            '    thermal.export_checkpoint_npz(p)   # fallback copy: best_state.npz + best_meta.json\n'
            '    print(p, "plain" if good else "NOT PLAIN", c["classes"], len(c["state_dict"]), "tensors")\n'
            'sys.exit(1 if bad else 0)\n')
    return run([sys.executable, '-c', code], work_rsa, 'checkpoint_check', env=env, check=False) == 0


def write_results(work_rsa, out_zip):
    """Zip the results (numbers, curves, weights; no caches, no frames) -> list of names."""
    pats = ['runs/E13/*', 'runs/thermal_*/*', 'splits/flir_*.txt', 'cache/thermal_counts.json']
    # runs/thermal_*/best_state.npz (checkpoint fallback) is included; the crop caches live in cache/ and never match
    names = sorted({os.path.relpath(p, work_rsa) for pat in pats for p in glob.glob(os.path.join(work_rsa, pat))
                    if os.path.isfile(p)})
    tmp = out_zip + '.tmp'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(os.path.join(work_rsa, n), n)
        # the config actually used (the working copy; --quick shrinks it) goes NEXT TO the results, never over
        # configs/E13.yaml of the project
        z.write(os.path.join(work_rsa, 'configs', 'E13.yaml'), 'runs/E13/config_used.yaml')
        for p in sorted(glob.glob(os.path.join(LOG_DIR, '*.log'))):
            z.write(p, f'runs/E13/kaggle_logs/{os.path.basename(p)}')
    os.replace(tmp, out_zip)
    return names


def summary(work_rsa):
    """Short printout of the headline numbers from runs/E13/metrics.json."""
    p = os.path.join(work_rsa, 'runs', 'E13', 'metrics.json')
    if not os.path.exists(p):
        return
    m = json.load(open(p))
    say('SUMMARY (mean over seeds)')
    for name, block in (('video test', m), ('image test', m.get('test_images') or {})):
        for arm, s in (block.get('seed_summary') or {}).items():
            f1 = '  '.join(f"{k[3:]} {v['mean']:.3f}" for k, v in s.items() if k.startswith('f1_'))
            print(f"  {name:10s} {arm:9s} acc {s['accuracy']['mean']:.3f} +- {s['accuracy']['std'] or 0:.3f}  "
                  f"macro-F1 {s['macro_f1']['mean']:.3f} +- {s['macro_f1']['std'] or 0:.3f}  | {f1}")
        for r in (block.get('domain_gap') or {}).get('rgb_model', []):
            print(f"  {name:10s} RGB model unchanged ({r['mode']}): acc {r['accuracy']:.3f}  macro-F1 shared "
                  f"{r['macro_f1']:.3f} on {r['n']} crops of {r['shared_classes']}")
    print(f"  train hardware: {m.get('train_hardware')}")


def main():
    global LOG_DIR
    ap = argparse.ArgumentParser(description='E13 thermal run on Kaggle (or locally with --bundle/--flir/--work)')
    ap.add_argument('--bundle', help='rsa_bundle.zip or extracted folder (default: search /kaggle/input)')
    ap.add_argument('--flir', help='FLIR_ADAS_v2 folder (default: search /kaggle/input)')
    ap.add_argument('--work', default='/kaggle/working', help='output folder (default /kaggle/working)')
    ap.add_argument('--resume', nargs='*', default=[], help='earlier rsa_thermal_results.zip files to resume from')
    ap.add_argument('--quick', action='store_true', help='2 epochs, seeds [0, 1]: plumbing check, NOT a result')
    ap.add_argument('--tests', choices=['subset', 'all', 'none'], default='subset')
    ap.add_argument('--max-hours', type=float, default=9.0, help='stop starting new runs after this (Kaggle limit 12 h)')
    ap.add_argument('--keep-work', action='store_true',
                    help='keep <work>/rsa (code copy and crop caches); default: delete it so the kernel output holds '
                         'only the results zip and logs')
    args = ap.parse_args()
    work = os.path.abspath(args.work)
    work_rsa = os.path.join(work, 'rsa')
    LOG_DIR = os.path.join(work, 'logs')
    os.makedirs(work, exist_ok=True)
    out_zip = os.path.join(work, RESULTS)

    bundle = find_bundle(args.bundle)
    say(f'bundle: {bundle}')
    unpack_bundle(bundle, work_rsa)
    env = gpu_check(work_rsa)
    env['PYTHONUNBUFFERED'] = '1'
    env['MPLBACKEND'] = 'Agg'
    if args.quick:
        quick_config(work_rsa, epochs=2, seeds=[0, 1])

    if args.tests != 'none':
        tests = ['tests'] if args.tests == 'all' else TEST_SUBSET
        run([sys.executable, '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + tests, work_rsa, 'tests', env=env)

    flir = find_flir(args.flir)
    say(f'FLIR root: {flir}  ({", ".join(sorted(os.listdir(flir)))})')
    link = os.path.join(work_rsa, 'data', 'flir', 'FLIR_ADAS_v2')
    os.makedirs(os.path.dirname(link), exist_ok=True)
    os.symlink(flir, link)

    restore_previous(work_rsa, args.resume)
    run([sys.executable, 'main.py', 'prep', '--which', 'flir', '--config', 'configs/E13.yaml'], work_rsa, 'prep', env=env)
    counts = json.load(open(os.path.join(work_rsa, 'cache', 'thermal_counts.json')))
    say(f"splits ({counts['val_source']}): videos {counts['videos']}, frames {counts['frames']}, "
        f"group check {counts['group_check']}")
    for split in ('train', 'val', 'test', 'test_images'):
        if split in counts:
            c = counts[split]
            print(f"  {split:11s} crops {c['saved_counts']}  day/night crops {c['daynight_crops']}  "
                  f"dropped small {c['dropped_small']}  capped {c['dropped_by_cap']}")
    print('  folder info:', json.dumps(counts.get('folder_info'), default=str)[:1500])

    seeds = config_seeds(work_rsa)
    budget_s, last_run_s, complete = args.max_hours * 3600, 0.0, True
    for arm in ARMS:
        for seed in seeds:
            if run_finished(work_rsa, arm, seed):
                say(f'thermal_{arm}_s{seed}: already finished (restored), skipped')
                continue
            if time.time() - T0 + 1.2 * last_run_s > budget_s:
                say(f'time budget of {args.max_hours} h reached before thermal_{arm}_s{seed}: stopping; '
                    f'rerun with this output attached to resume')
                complete = False
                break
            t = time.time()
            run([sys.executable, 'main.py', 'train', 'configs/E13.yaml', '--arm', arm, '--seed', str(seed)],
                work_rsa, f'train_{arm}_s{seed}', env=env)
            last_run_s = time.time() - t
            write_results(work_rsa, out_zip)               # partial results survive a later failure
        if not complete:
            break
    if complete:
        run([sys.executable, 'main.py', 'exp', 'configs/E13.yaml'], work_rsa, 'exp', env=env)
    ok = check_checkpoints(work_rsa, env)
    names = write_results(work_rsa, out_zip)
    say(f'{out_zip}: {len(names)} files, {os.path.getsize(out_zip) / 1e6:.1f} MB; checkpoints plain: {ok}; '
        f'experiment complete: {complete}{" (QUICK MODE, not a result)" if args.quick else ""}')
    summary(work_rsa)
    if not args.keep_work:
        shutil.rmtree(work_rsa, ignore_errors=True)       # crop caches are derived FLIR data: not kept as output
    if not ok:
        raise SystemExit('a checkpoint is not loadable with weights_only=True: see checkpoint_check.log')


if __name__ == '__main__':
    main()
