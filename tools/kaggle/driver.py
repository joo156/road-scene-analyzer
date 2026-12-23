"""Run E13 on Kaggle from this laptop with the `kaggle` CLI (needs a Kaggle API token set up for the CLI).

  driver.py all        bundle -> upload (private dataset) -> push kernel -> wait -> download -> unpack
  driver.py bundle     build dist/kaggle/rsa-code-bundle/ (tools/kaggle/make_bundle.py)
  driver.py upload     create the PRIVATE dataset <user>/rsa-code-bundle, or add a new version; wait until ready
  driver.py push       write dist/kaggle/kernel/ (train_thermal.py + kernel-metadata.json for <user>) and push it
  driver.py status     print the kernel status once
  driver.py wait       poll until the kernel is complete / error / cancelled
  driver.py download   fetch rsa_thermal_results.zip and the logs into dist/kaggle/output/
  driver.py unpack     unzip runs/E13, runs/thermal_*, splits/flir_*.txt, cache/thermal_counts.json into the project

The username comes from --user or `kaggle config view`. The token file is never opened or printed by this
script; the CLI reads it itself. --dry-run prints the commands instead of running them.
Usage: .venv/bin/python tools/kaggle/driver.py all [--user NAME] [--kaggle /path/to/kaggle] [--dry-run]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_bundle  # noqa: E402

FLIR_SLUG = 'samdazel/teledyne-flir-adas-thermal-dataset-v2'
KERNEL_SLUG = 'rsa-thermal-e13'
DIST = os.path.join(ROOT, 'dist', 'kaggle')
RESULTS = 'rsa_thermal_results.zip'
UNPACK_OK = (re.compile(r'^runs/E13/[^/]+$'), re.compile(r'^runs/E13/kaggle_logs/[^/]+$'),
             re.compile(r'^runs/thermal_[A-Za-z0-9_]+/[^/]+$'), re.compile(r'^splits/flir_[a-z_]+\.txt$'),
             re.compile(r'^cache/thermal_counts\.json$'))


def default_kaggle():
    for p in (shutil.which('kaggle'), os.path.expanduser('~/.venvs/kaggle-cli/bin/kaggle')):
        if p and os.path.exists(p):
            return p
    return 'kaggle'


def cli(args, cmd, check=True, capture=False):
    """Run `kaggle <cmd>`; in --dry-run only print it. Returns CompletedProcess (or None in dry run)."""
    full = [args.kaggle] + cmd
    print('$ ' + ' '.join(full), flush=True)
    if args.dry_run:
        return None
    r = subprocess.run(full, text=True, capture_output=capture)
    if capture and r.stdout:
        print(r.stdout.strip())
    if check and r.returncode != 0:
        raise SystemExit(f'kaggle {cmd[0]} {cmd[1] if len(cmd) > 1 else ""} failed (exit {r.returncode}): '
                         f'{(r.stderr or "").strip()[:500]}')
    return r


def username(args):
    """--user, else the 'username:' line of `kaggle config view` (only that line is parsed)."""
    if args.user:
        return args.user
    if args.dry_run:
        return 'USERNAME'
    r = subprocess.run([args.kaggle, 'config', 'view'], text=True, capture_output=True)
    m = re.search(r'username:\s*(\S+)', r.stdout or '')
    if not m or m.group(1) in ('None', ''):
        raise SystemExit('could not read the username from `kaggle config view`; pass --user YOUR_KAGGLE_NAME')
    return m.group(1)


def step_bundle(args, user):
    info = make_bundle.build(os.path.join(DIST, make_bundle.DATASET_SLUG), user)
    print(json.dumps(info, indent=1))
    return info


def step_upload(args, user):
    """Create the private code dataset, or add a version if it exists; then wait until Kaggle marks it ready."""
    folder = os.path.join(DIST, make_bundle.DATASET_SLUG)
    if not os.path.exists(os.path.join(folder, 'rsa_bundle.zip')):
        step_bundle(args, user)
    ds = f'{user}/{make_bundle.DATASET_SLUG}'
    exists = (not args.dry_run) and subprocess.run([args.kaggle, 'datasets', 'status', ds],
                                                   text=True, capture_output=True).returncode == 0
    if exists:
        cli(args, ['datasets', 'version', '-p', folder, '-m', f'bundle {time.strftime("%Y-%m-%d %H:%M")}', '-q'])
    else:
        cli(args, ['datasets', 'create', '-p', folder, '-q'])          # private unless --public is given
    if args.dry_run:
        return
    for _ in range(60):
        r = subprocess.run([args.kaggle, 'datasets', 'status', ds], text=True, capture_output=True)
        out = (r.stdout or '').strip().lower()
        print(f'dataset {ds}: {out or r.stderr.strip()[:200]}', flush=True)
        if 'ready' in out:
            return
        time.sleep(10)
    raise SystemExit(f'dataset {ds} is not ready after 10 minutes; check it on kaggle.com and rerun `driver.py push`')


def kernel_dir(user):
    """dist/kaggle/kernel/ with the kernel script and its metadata filled in for this user."""
    d = os.path.join(DIST, 'kernel')
    os.makedirs(d, exist_ok=True)
    src = os.path.join(HERE, 'kernel')
    shutil.copy(os.path.join(src, 'train_thermal.py'), os.path.join(d, 'train_thermal.py'))
    meta = json.load(open(os.path.join(src, 'kernel-metadata.json')))
    meta['id'] = f'{user}/{KERNEL_SLUG}'
    meta['dataset_sources'] = [f'{user}/{make_bundle.DATASET_SLUG}', FLIR_SLUG]
    with open(os.path.join(d, 'kernel-metadata.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    return d, meta


def step_push(args, user):
    d, meta = kernel_dir(user)
    print(json.dumps(meta, indent=1))
    cli(args, ['kernels', 'push', '-p', d, '--accelerator', meta.get('machine_shape') or 'NvidiaTeslaT4'])


def kernel_status(args, user):
    r = cli(args, ['kernels', 'status', f'{user}/{KERNEL_SLUG}'], check=False, capture=True)
    return '' if r is None else ((r.stdout or '') + (r.stderr or '')).lower()


def step_wait(args, user, poll_s=60, max_hours=11.5):
    """Poll the kernel status until it finishes. Returns the final status text."""
    if args.dry_run:
        kernel_status(args, user)
        return 'dry-run'
    t0 = time.time()
    while time.time() - t0 < max_hours * 3600:
        s = kernel_status(args, user)
        if any(k in s for k in ('complete', 'error', 'cancel')):
            return s
        time.sleep(poll_s)
    raise SystemExit('kernel still running after the wait limit; run `driver.py wait` again later')


def step_download(args, user):
    out = os.path.join(DIST, 'output')
    os.makedirs(out, exist_ok=True)
    cli(args, ['kernels', 'output', f'{user}/{KERNEL_SLUG}', '-p', out, '-o',
               '--file-pattern', r'(rsa_thermal_results\.zip|.*\.log|.*\.txt)$'])
    return os.path.join(out, RESULTS)


def unpack(zip_path, root=ROOT, allow_quick=False):
    """Extract only the expected result files of the results zip into the project (no path tricks, no code,
    no config overwrite). Refuses a quick-mode zip (fewer epochs / seeds) unless allow_quick."""
    if not os.path.exists(zip_path):
        raise SystemExit(f'{zip_path} not found: run `driver.py download` first')
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        used = z.read('runs/E13/config_used.yaml').decode() if 'runs/E13/config_used.yaml' in names else ''
        quick = bool(re.search(r'epochs: (?!30\b)\d+', used)) or (used and not re.search(r'^seeds: \[0, 1, 2\]', used, re.M))
        if quick and not allow_quick:
            raise SystemExit('this results zip comes from a --quick run (fewer epochs or seeds): not unpacked')
        if 'runs/E13/metrics.json' not in names:
            print('WARNING: no runs/E13/metrics.json in the zip (experiment incomplete?); unpacking finished runs only')
        done, skipped = [], []
        for n in names:
            if n.endswith('/'):
                continue
            if '..' in n.split('/') or n.startswith('/') or not any(p.match(n) for p in UNPACK_OK):
                skipped.append(n)
                continue
            dest = os.path.join(root, n)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(n) as src, open(dest, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            done.append(n)
    print(f'unpacked {len(done)} files into {root}; skipped {len(skipped)}: {skipped[:10]}')
    return done, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description='E13 on Kaggle: bundle, upload, push, wait, download, unpack')
    ap.add_argument('step', choices=['all', 'bundle', 'upload', 'push', 'status', 'wait', 'download', 'unpack'])
    ap.add_argument('--user', help='Kaggle username (default: from `kaggle config view`)')
    ap.add_argument('--kaggle', default=default_kaggle(), help='kaggle CLI executable')
    ap.add_argument('--dry-run', action='store_true', help='print the kaggle commands, run nothing remote')
    ap.add_argument('--zip', default=os.path.join(DIST, 'output', RESULTS), help='results zip for unpack')
    ap.add_argument('--allow-quick', action='store_true', help='unpack a --quick results zip (testing only)')
    args = ap.parse_args(argv)
    user = username(args)
    if args.step in ('all', 'bundle'):
        step_bundle(args, user)
    if args.step in ('all', 'upload'):
        step_upload(args, user)
    if args.step in ('all', 'push'):
        step_push(args, user)
    if args.step == 'status':
        print(kernel_status(args, user))
    if args.step in ('all', 'wait'):
        print('final status:', step_wait(args, user))
    if args.step in ('all', 'download'):
        step_download(args, user)
    if args.step in ('all', 'unpack') and not args.dry_run:
        unpack(args.zip, allow_quick=args.allow_quick)


if __name__ == '__main__':
    main()
