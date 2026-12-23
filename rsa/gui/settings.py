"""GUI defaults shared by every tab: project paths, the base config (configs/demo.yaml), the TuSimple camera
the sliders start on, the sample boxes, and the GUI-only config helpers.

BASE_CFG is read through this module (`settings.BASE_CFG`) everywhere in rsa.gui, so a test that replaces it sees
its config in every tab. Config paths are relative to the project root; _abs makes them work from any cwd.
"""
from __future__ import annotations

import os

import pandas as pd

from rsa import lanes as lanes_mod
from rsa import pipeline
from rsa.gui import helpers as gh


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # project root
DEFAULT_CONFIG = os.path.join(ROOT, 'configs', 'demo.yaml')
CUSTOM_CAMERA = os.path.join(ROOT, 'configs', 'camera_custom.yaml')
SAMPLES_DIR = os.path.join(ROOT, 'samples')   # the 3 TuSimple example frames and the sample clips (in the repository)
# Extra Image-tab examples after the TuSimple samples: Wikimedia road photos (in the repository; authors in
# annotations/sign_scenes/SOURCES.csv). Four where homography sign matching succeeded in E4 (runs/E4/real_trials.csv:
# do_not_enter, wrong_way, one_way_left, speed_limit_25), plus neg_03: lanes and cars from another camera.
SIGN_EXAMPLES = ('dne_01.jpg', 'ww_03.jpg', 'ow_01.jpg', 'sl_04.jpg', 'neg_03.jpg')
DEMO_REFS = os.path.join(ROOT, 'annotations', 'ref_signs', 'demo')
BOX_HEADERS = ['x', 'y', 'width', 'height']


def _abs(p):
    """Config paths are relative to the project root; make them work from any cwd."""
    return p if not p or os.path.isabs(p) else os.path.join(ROOT, p)


# ---------------------------------------------------------------- defaults from the config files

BASE_CFG = pipeline.load_config(DEFAULT_CONFIG)
BASE_CAM = lanes_mod.load_camera(_abs(BASE_CFG['camera']))
TOPVIEW_WH = tuple(BASE_CAM['topview_wh'])
DEFAULT_PARAMS = gh.params_from_camera(BASE_CAM)  # sliders start on camera_tusimple.yaml exactly
SAMPLE_BOXES = pd.read_csv(os.path.join(SAMPLES_DIR, 'boxes.csv')) if os.path.exists(
    os.path.join(SAMPLES_DIR, 'boxes.csv')) else pd.DataFrame(columns=['image_id'] + BOX_HEADERS)


def gui_cfg(cfg) -> dict:
    """GUI-only settings: the chosen config's gui block, else demo.yaml's (the experiment configs have none)."""
    return (cfg or {}).get('gui') or BASE_CFG.get('gui') or {}


def detector_input_size(cfg):
    """gui.detector_min_size: shorter side the COCO proposal detector resizes to (None = torchvision's 800)."""
    v = gui_cfg(cfg).get('detector_min_size')
    return None if v is None else int(v)


def distance_cfg(cfg):
    """The config whose distance block is used: the chosen one, or demo.yaml when it has none (E1 to E7)."""
    return cfg if 'distance' in cfg else BASE_CFG
