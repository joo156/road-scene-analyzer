"""Hugging Face Space entry point of the Road Scene Analyzer (public online demo).

tools/deploy/build_space.py copies this file to dist/hf-space/app.py, next to an unchanged copy of rsa/, configs/,
the examples and the three trained models. It builds the same app as the project's app.py (rsa.gui.layout.build_ui:
Image, Video and Thermal tabs, examples, Stop buttons) and, before launch, locks what a visitor of a public page must
not change. Nothing in the project is modified; locally `.venv/bin/python app.py` stays exactly as it was.

Locks (lock_for_public):
  * Advanced settings path fields (pipeline config, lane / object weights, sign reference folder) are read-only, and
    every handler reads server-side copies of them (gr.State, never taken from a request), so no crafted call can
    make the server open another file;
  * the inference device is fixed to cpu (Gradio rejects any value outside the dropdown choices);
  * "Save camera YAML" and its help text are hidden and the handler writes nothing;
  * a video run is capped at MAX_FRAMES frames (default DEFAULT_FRAMES; Gradio rejects slider values above the max);
  * the queue runs one job per event at a time with at most 20 waiting, and no REST route skips it.

Try it locally from the built folder (no browser is opened):
    cd dist/hf-space && GRADIO_SERVER_NAME=127.0.0.1 PORT=7868 ../../.venv/bin/python app.py
"""
from __future__ import annotations

import logging
import os
import sys


def _add_project_root():
    """rsa/ sits next to this file in the built Space; in the repository it is two folders up (tools/deploy/)."""
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (here, os.path.dirname(os.path.dirname(here))):
        if os.path.isdir(os.path.join(root, 'rsa')):
            if root not in sys.path:
                sys.path.insert(0, root)
            return root
    return here


ROOT = _add_project_root()

import gradio as gr  # noqa: E402

from rsa.gui import model_cache  # noqa: E402
from rsa.gui.layout import CSS, HEAD, JS, THEME, build_ui  # noqa: E402
from rsa.gui.video_tab import video_time_note  # noqa: E402

log = logging.getLogger('rsa.space')

PATH_LABELS = ('Pipeline config', 'Lane CNN weights', 'Object CNN weights', 'Sign reference folder')
DEVICE_LABEL = 'Inference device'
SAVE_BUTTON = 'Save camera YAML'
SAVE_HELP_MARK = 'camera_custom.yaml'       # the help line under the Save button names the file it writes
MAX_FRAMES_LABEL = 'Max frames to process'
MAX_FRAMES = 150        # one visitor cannot hold the free 2-vCPU machine for many minutes
DEFAULT_FRAMES = 100
QUEUE = dict(default_concurrency_limit=1, max_size=20, api_open=False)


def _components(demo, cls, label=None):
    return [b for b in demo.blocks.values() if isinstance(b, cls) and (label is None or b.label == label)]


def _one(found, what):
    """Exactly one match, else stop: a layout change must break the Space build, not ship it unlocked."""
    if len(found) != 1:
        raise LookupError(f'space_app: expected one {what} in build_ui(), found {len(found)}; update tools/deploy/'
                          'space_app.py to the new layout')
    return found[0]


def _fns(demo, name):
    return [bf for bf in demo.fns.values() if getattr(bf.fn, '__name__', '') == name]


def save_camera_disabled(*_vals):
    """Replaces on_save_camera in the Space: visitors never write files on the server (the button is hidden too)."""
    return '<p class="rsa-help">Saving a camera file is turned off in the online demo.</p>'


def lock_for_public(demo):
    """Lock the Blocks from build_ui() for a public page (see the module docstring); returns the same Blocks.
    Component props are read when Gradio builds the page config at launch, so this must run before launch."""
    # 1. path fields: read-only, and the handlers get server-side copies instead of the request's values
    texts = [_one(_components(demo, gr.Textbox, lab), f'textbox {lab!r}') for lab in PATH_LABELS]
    for t in texts:
        t.interactive = False
    with demo:   # re-entering the Blocks adds the State copies to the same app
        copies = {id(t): gr.State(t.value) for t in texts}
    for bf in demo.fns.values():
        if any(id(b) in copies for b in bf.inputs):
            bf.inputs = [copies.get(id(b), b) for b in bf.inputs]

    # 2. device: cpu only (Dropdown.preprocess rejects a value outside its choices)
    device = _one(_components(demo, gr.Dropdown, DEVICE_LABEL), f'dropdown {DEVICE_LABEL!r}')
    device.choices = [('cpu', 'cpu')]
    device.value = 'cpu'
    device.interactive = False

    # 3. Save camera YAML: hidden, with its help line, and the handler writes nothing
    save = _one([b for b in _components(demo, gr.Button) if b.value == SAVE_BUTTON], f'button {SAVE_BUTTON!r}')
    save.visible = False
    for h in _components(demo, gr.HTML):
        if isinstance(h.value, str) and SAVE_HELP_MARK in h.value:
            h.visible = False
    _one(_fns(demo, 'on_save_camera'), 'on_save_camera event').fn = save_camera_disabled

    # 4. video length cap (Slider.preprocess rejects values above the maximum) and the matching time note
    v_max = _one(_components(demo, gr.Slider, MAX_FRAMES_LABEL), f'slider {MAX_FRAMES_LABEL!r}')
    v_max.maximum = MAX_FRAMES
    v_max.value = v_max.postprocess(DEFAULT_FRAMES)
    for md in _components(demo, gr.Markdown):
        if 'rsa-eta' in (md.elem_classes or []):
            md.value = md.postprocess(video_time_note(DEFAULT_FRAMES))

    # 5. queue: one job per event at a time, at most 20 waiting, no REST route around it
    demo.queue(**QUEUE)
    return demo


def cpu_quota(cpu_max='/sys/fs/cgroup/cpu.max', v1_dir='/sys/fs/cgroup/cpu'):
    """CPUs the container may use (cgroup v2 cpu.max or v1 cfs quota), or None without a quota (a laptop)."""
    try:
        with open(cpu_max) as f:
            quota, period = f.read().split()[:2]
        if quota != 'max' and int(period) > 0:
            return max(1, round(int(quota) / int(period)))
    except (OSError, ValueError):
        pass
    try:
        with open(os.path.join(v1_dir, 'cpu.cfs_quota_us')) as f:
            quota = int(f.read())
        with open(os.path.join(v1_dir, 'cpu.cfs_period_us')) as f:
            period = int(f.read())
        if quota > 0 and period > 0:
            return max(1, round(quota / period))
    except (OSError, ValueError):
        pass
    return None


def limit_threads():
    """Match torch / OpenCV threads to the container's CPU quota (the free Space has 2 vCPU, but the machine shows
    all host cores, and too many threads slow every inference down). Skipped when OMP_NUM_THREADS is set or there
    is no quota. Returns the thread count used, or None."""
    if os.environ.get('OMP_NUM_THREADS'):
        return None
    n = cpu_quota()
    if not n:
        return None
    import cv2
    import torch
    if torch.get_num_threads() > n:
        torch.set_num_threads(n)
    cv2.setNumThreads(n)
    return n


def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    n = limit_threads()
    if n:
        log.info('CPU quota %d: torch and OpenCV use %d threads', n, n)
    model_cache.preload_models()   # background thread: CNN seams, SIFT references, detector + one warm-up inference
    demo = lock_for_public(build_ui())
    demo.launch(server_name=os.environ.get('GRADIO_SERVER_NAME', '0.0.0.0'),
                server_port=int(os.environ.get('PORT') or os.environ.get('GRADIO_SERVER_PORT') or 7860),
                share=False, inbrowser=False, theme=THEME, css=CSS, js=JS, head=HEAD,
                footer_links=[],   # no Gradio footer ("Use via API", "Built with Gradio", "Settings"), as app.py
                ssr_mode=False)    # client-side rendering, as tested locally


if __name__ == '__main__':
    main()
