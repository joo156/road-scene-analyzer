"""Build the Hugging Face Space folder of the online demo: dist/hf-space/ (gitignored, rebuilt from scratch each time).

    .venv/bin/python tools/deploy/build_space.py              # -> dist/hf-space/
    .venv/bin/python tools/deploy/build_space.py --out dist/x  # another folder (must be inside dist/)

It copies only what the running app needs, unchanged: rsa/ (no caches), configs/, the sign references and sign
scenes (with SOURCES.csv), the GUI examples (samples/, data/flir_samples/) and the three trained models with the
files the GUI reads next to them (bias, temperature, meta, E13 metrics). tools/deploy/space_app.py becomes app.py
(the same app as the project's app.py, locked for a public page). It also writes the Space files:
  * README.md: the Spaces YAML header (sdk gradio, sdk_version = the installed gradio) and a short description;
  * requirements.txt: CPU-only torch wheels and the exact versions installed in this .venv (run it with
    .venv/bin/python), gradio excluded (Spaces installs it from sdk_version);
  * packages.txt: ffmpeg (Gradio converts the annotated mp4 to H.264 with it when OpenCV on Linux cannot write
    H.264 itself).
Not copied: tests/, tools/, docs/, splits/, other runs, datasets, caches, .venv, .git.
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DIST = os.path.join(ROOT, 'dist')
DEFAULT_OUT = os.path.join(DIST, 'hf-space')
ENTRY = os.path.join(ROOT, 'tools', 'deploy', 'space_app.py')

# folders copied whole (minus SKIP)
TREES = ('rsa', 'configs', 'annotations/ref_signs', 'annotations/sign_scenes', 'data/flir_samples')
# single files and patterns; every entry must match at least one file, so a missing model stops the build
FILES = (
    'samples/boxes.csv', 'samples/road_0*.jpg', 'samples/video_*.mp4',
    'runs/lane_cnn_s0/best.pt', 'runs/lane_cnn_s0/config.yaml', 'runs/lane_cnn_s0/meta.json',
    'runs/object_cnn_noaug_s0/best.pt', 'runs/object_cnn_noaug_s0/bias.json',
    'runs/object_cnn_noaug_s0/temperature.json', 'runs/object_cnn_noaug_s0/config.yaml',
    'runs/object_cnn_noaug_s0/meta.json',
    'runs/thermal_finetune_s1/best.pt', 'runs/thermal_finetune_s1/meta.json',
    'runs/thermal_finetune_s1/config.yaml', 'runs/thermal_finetune_s1/curves.csv',
    'runs/E13/metrics.json', 'runs/E13/metrics.md',
)
SKIP = ('__pycache__', '*.pyc', '.DS_Store', '*.faststart.tmp', '.pytest_cache')

# Space requirements: CPU torch wheels, then these at the versions installed here (gradio comes from sdk_version)
TORCH_INDEX = 'https://download.pytorch.org/whl/cpu'
PINNED = ('numpy', 'scipy', 'scikit-learn', 'opencv-python-headless', 'pandas', 'pyyaml', 'matplotlib', 'pillow')

TITLE = 'Road Scene Analyzer'
SHORT_DESCRIPTION = 'Lanes, vehicles, signs and thermal objects from road images'
PYTHON_VERSION = '3.11'

README_BODY = """\
# Road Scene Analyzer

A computer-vision demo for dash-cam road scenes, built for the CSE 353 Computer Vision final project. Lanes, signs
and distances come from our own pipeline, and every box is named by our own small CNNs trained for this project; a
pretrained COCO detector only proposes where the boxes are.

## The three tabs

- **Image**: drop a road photo. The app finds the ego-lane lines (classical candidates, RANSAC in a bird's-eye
  view, cleaned by our lane-patch CNN), names every vehicle box with our object CNN, matches traffic signs with
  SIFT and a homography, and gives distances for the calibrated TuSimple camera. Click a row of the box table to
  see a Grad-CAM explanation.
- **Video**: drop a short dash-cam clip. Lanes and vehicles are tracked over time, with a lane-departure warning,
  a forward collision warning, the ego speed and a trip safety report. In this online demo a run covers at most
  150 frames (100 by default, under Video settings).
- **Thermal**: drop an 8-bit thermal camera frame (white-hot gray, such as FLIR 640x512). Our thermal CNN names
  people, bicycles and cars.

## How to use

Drop a photo, clip or thermal frame on the tab, or click one of the examples under the drop zone. The analysis
starts by itself; the Stop button ends a run early.

This Space runs on a free CPU machine, so a photo or thermal frame takes a few seconds and a short clip a few
minutes; jobs from several visitors wait in a queue. The first analysis after a restart is slower while the models
load.
"""


def _skip(name):
    return any(fnmatch.fnmatch(name, pat) for pat in SKIP)


def copy_tree(src, dst):
    shutil.copytree(src, dst, ignore=lambda d, names: [n for n in names if _skip(n)], dirs_exist_ok=True)


def collect_files():
    """Relative paths of FILES (patterns expanded); raises FileNotFoundError when an entry matches nothing."""
    out = []
    for pat in FILES:
        hits = sorted(glob.glob(os.path.join(ROOT, pat)))
        if not hits:
            raise FileNotFoundError(f'build_space: {pat} not found in {ROOT}')
        out += [os.path.relpath(h, ROOT) for h in hits]
    return out


def _version(dist):
    try:
        return version(dist)
    except PackageNotFoundError:
        raise SystemExit(f'build_space: {dist} is not installed in {sys.executable}; run this script with the '
                         'project .venv (.venv/bin/python tools/deploy/build_space.py)')


def requirements_txt():
    torch_v = _version('torch').split('+')[0]
    tv_v = _version('torchvision').split('+')[0]
    lines = [f'--extra-index-url {TORCH_INDEX}', f'torch=={torch_v}+cpu', f'torchvision=={tv_v}+cpu']
    lines += [f'{name}=={_version(name)}' for name in PINNED]
    return '\n'.join(lines) + '\n'


def readme_md():
    assert len(SHORT_DESCRIPTION) <= 60, 'Spaces short_description is limited to 60 characters'
    header = '\n'.join([
        '---',
        f'title: {TITLE}',
        'emoji: 🚗',
        'colorFrom: blue',
        'colorTo: indigo',
        'sdk: gradio',
        f'sdk_version: "{_version("gradio")}"',
        f'python_version: "{PYTHON_VERSION}"',
        'app_file: app.py',
        'pinned: false',
        f'short_description: {SHORT_DESCRIPTION}',
        '---',
    ])
    return header + '\n\n' + README_BODY


def build(out=DEFAULT_OUT):
    """Rebuild `out` from scratch (only inside dist/, so nothing else can be deleted). Returns sorted relative paths
    of every file written."""
    out = os.path.abspath(out)
    if os.path.commonpath([out, DIST]) != DIST or out == DIST:
        raise SystemExit(f'build_space: the output folder must be inside {DIST}, got {out}')
    files = collect_files()           # fail before deleting anything
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    shutil.copy2(ENTRY, os.path.join(out, 'app.py'))
    for tree in TREES:
        copy_tree(os.path.join(ROOT, tree), os.path.join(out, tree))
    for rel in files:
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, rel), os.path.join(out, rel))
    for name, text in (('README.md', readme_md()), ('requirements.txt', requirements_txt()),
                       ('packages.txt', 'ffmpeg\n')):
        with open(os.path.join(out, name), 'w', encoding='utf-8') as f:
            f.write(text)
    written = []
    for d, _, names in os.walk(out):
        written += [os.path.relpath(os.path.join(d, n), out) for n in names]
    return sorted(written)


def _size(path):
    return sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(path) for n in names)


def main():
    ap = argparse.ArgumentParser(description='Build the Hugging Face Space folder (default dist/hf-space/)')
    ap.add_argument('--out', default=DEFAULT_OUT, help='output folder inside dist/ (rebuilt from scratch)')
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    written = build(out)
    top = {}
    for rel in written:
        key = rel.split(os.sep)[0] if os.sep in rel else rel
        top[key] = top.get(key, 0) + os.path.getsize(os.path.join(out, rel))
    for key in sorted(top):
        print(f'  {key:<22} {top[key] / 1e6:8.2f} MB')
    print(f'{len(written)} files, {_size(out) / 1e6:.1f} MB in {os.path.relpath(out, ROOT)}')


if __name__ == '__main__':
    main()
