"""Build the code bundle for the Kaggle thermal run (E13): one zip with everything the kernel needs.

Output folder (default dist/kaggle/rsa-code-bundle/, gitignored):
  rsa_bundle.zip          rsa/, configs/, main.py, requirements.txt, tests/, splits/*.txt, tools/kaggle/,
                          runs/object_cnn_noaug_s0/{best.pt, bias.json, temperature.json, config.yaml, meta.json}
  dataset-metadata.json   for `kaggle datasets create/version -p <folder>` (PRIVATE dataset <user>/rsa-code-bundle)
  MANIFEST.txt            every file in the zip with its size

Not included: .venv, .git, data/, cache/, docs/, samples/, annotations/, every other run folder,
__pycache__. The BDD weights are read through the runs/ symlink (the real file is copied).
Usage: .venv/bin/python tools/kaggle/make_bundle.py [--user USERNAME] [--out DIR]
"""
import argparse
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INCLUDE_DIRS = ['rsa', 'configs', 'tests', 'tools/kaggle']
INCLUDE_FILES = ['main.py', 'requirements.txt']
BDD_RUN = 'runs/object_cnn_noaug_s0'
BDD_FILES = ['best.pt', 'bias.json', 'temperature.json', 'config.yaml', 'meta.json']
SKIP_PARTS = {'__pycache__', '.pytest_cache', '.DS_Store', '.git', '.venv'}
SKIP_SUFFIXES = ('.pyc', '.pyo', '.npz', '.zip')
DATASET_SLUG = 'rsa-code-bundle'


def bundle_files(root: str = ROOT) -> list[tuple[str, str]]:
    """(absolute source path, path inside the zip) for every bundled file, sorted. Missing BDD weights are an
    error (the fine-tune arm and the domain-gap row need them)."""
    out = []
    for d in INCLUDE_DIRS:
        for base, dirs, files in os.walk(os.path.join(root, d)):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_PARTS)
            for f in sorted(files):
                if f in SKIP_PARTS or f.endswith(SKIP_SUFFIXES):
                    continue
                p = os.path.join(base, f)
                out.append((p, os.path.relpath(p, root)))
    for f in INCLUDE_FILES:
        out.append((os.path.join(root, f), f))
    for f in sorted(os.listdir(os.path.join(root, 'splits'))):
        if f.endswith('.txt'):
            out.append((os.path.join(root, 'splits', f), f'splits/{f}'))
    for f in BDD_FILES:
        p = os.path.join(root, BDD_RUN, f)
        if not os.path.exists(p):              # follows the symlink; a dangling link counts as missing
            if f == 'best.pt':
                raise SystemExit(f'{p} not found: download the weights (README section 13) before bundling')
            continue
        out.append((os.path.realpath(p), f'{BDD_RUN}/{f}'))
    return sorted(set(out), key=lambda t: t[1])


def build(out_dir: str, user: str, root: str = ROOT) -> dict:
    """Write rsa_bundle.zip, dataset-metadata.json and MANIFEST.txt into out_dir. Returns a summary dict."""
    os.makedirs(out_dir, exist_ok=True)
    files = bundle_files(root)
    zpath = os.path.join(out_dir, 'rsa_bundle.zip')
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for src, arc in files:
            z.write(src, f'rsa_bundle/{arc}')
    with open(os.path.join(out_dir, 'MANIFEST.txt'), 'w') as fh:
        fh.write(''.join(f'{os.path.getsize(s):>10}  {a}\n' for s, a in files))
    meta = {'title': 'rsa code bundle', 'id': f'{user}/{DATASET_SLUG}', 'licenses': [{'name': 'other'}],
            'subtitle': 'Road Scene Analyzer code for the E13 thermal run (private, course project)'}
    with open(os.path.join(out_dir, 'dataset-metadata.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)
    return {'zip': zpath, 'n_files': len(files), 'zip_bytes': os.path.getsize(zpath), 'dataset_id': meta['id']}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--user', default='USERNAME', help='Kaggle username (for dataset-metadata.json id)')
    ap.add_argument('--out', default=os.path.join(ROOT, 'dist', 'kaggle', DATASET_SLUG))
    args = ap.parse_args(argv)
    info = build(args.out, args.user)
    print(json.dumps(info, indent=1))
    return info


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
