"""Thermal tab of the GUI (rsa.gui.layout.build_thermal_tab / rsa.gui.thermal_tab.on_thermal, rsa.thermal GUI section, rsa.box_proposals
thermal_proposals, rsa.gui thermal cards and KPIs).

The tests do not depend on the trained thermal weights of the repository: every test that needs a model writes a tiny
random checkpoint in the contract format (rsa.models.save_checkpoint, 4 classes) to tmp_path and points the tab there.
The real FLIR sample frames (data/flir_samples, in the repository) are used where present; those tests skip without
them."""
import copy
import glob
import json
import os
import re
import warnings

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from rsa import models, thermal
from rsa import box_proposals as P
from rsa.gui import theme
from rsa.gui import components as ui_c
from rsa.gui import kpi

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SAMPLES = sorted(glob.glob(os.path.join(ROOT, 'data', 'flir_samples', '*.jpg')))
CLASSES = ['background', 'person', 'bicycle', 'car']


def make_ckpt(run_dir, val_f1=None, curves=None, seed=0):
    """Random 4-class ObjectCNN checkpoint (rsa.models.save_checkpoint format) plus optional meta.json / curves.csv."""
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(seed)
    m = models.build_model('object_cnn', 4)
    models.save_checkpoint(os.path.join(run_dir, 'best.pt'), m, 'object_cnn', 4,
                           {'mean': [0.4] * 3, 'std': [0.2] * 3}, CLASSES)
    if val_f1 is not None:
        with open(os.path.join(run_dir, 'meta.json'), 'w') as fh:
            json.dump({'seed': seed, 'best_val_f1': val_f1, 'best_epoch': 3}, fh)
    if curves is not None:
        pd.DataFrame({'epoch': range(1, len(curves) + 1), 'val_f1': curves}).to_csv(
            os.path.join(run_dir, 'curves.csv'), index=False)
    return os.path.join(run_dir, 'best.pt')


def gray_frame(h=512, w=640, seed=0):
    """Synthetic white-hot thermal frame: dark road, two warm blobs."""
    rng = np.random.default_rng(seed)
    a = np.clip(rng.normal(70, 6, (h, w)), 0, 255).astype(np.uint8)
    cv2.rectangle(a, (100, 200), (140, 300), 210, -1)
    cv2.rectangle(a, (300, 250), (420, 320), 180, -1)
    return a


# ---------------------------------------------------------------- weights choice (validation only)

def test_weights_discovery_picks_best_validation_not_test(tmp_path):
    runs = tmp_path / 'runs'
    make_ckpt(str(runs / 'thermal_scratch_s0'), val_f1=0.70)
    make_ckpt(str(runs / 'thermal_finetune_s1'), val_f1=0.80)
    make_ckpt(str(runs / 'thermal_finetune_s2'), curves=[0.5, 0.78, 0.74])        # no meta.json: curves.csv max
    os.makedirs(runs / 'thermal_scratch_s1')                                         # best val, but no best.pt
    (runs / 'thermal_scratch_s1' / 'meta.json').write_text(json.dumps({'best_val_f1': 0.99}))
    # the TEST set favours scratch_s0 by far: it must not matter
    os.makedirs(runs / 'E13')
    summ = {'scratch': {'macro_f1': {'mean': 0.95, 'std': 0.0, 'n': 1}},
            'finetune': {'macro_f1': {'mean': 0.10, 'std': 0.0, 'n': 2}}}
    (runs / 'E13' / 'metrics.json').write_text(json.dumps({'classes': CLASSES, 'seed_summary': summ}))
    cands = thermal.discover_thermal_runs(str(runs))
    assert [c['run'] for c in cands] == ['thermal_finetune_s1', 'thermal_finetune_s2', 'thermal_scratch_s0']
    assert cands[1]['val_f1'] == pytest.approx(0.78) and cands[1]['source'].startswith('curves.csv')
    info = thermal.choose_thermal_weights({'weights': 'auto', 'runs': str(runs)}, str(tmp_path))
    assert info['run'] == 'thermal_finetune_s1' and info['val_f1'] == pytest.approx(0.80)
    assert info['weights'].endswith(os.path.join('thermal_finetune_s1', 'best.pt'))
    assert 'validation' in info['reason'] and 'test scores are not used' in info['reason']
    # run_val_score reads only meta.json / curves.csv of the run folder
    assert thermal.run_val_score(str(runs / 'E13')) == (None, 'no validation record')


def test_weights_explicit_path_and_missing(tmp_path):
    w = make_ckpt(str(tmp_path / 'mine' / 'thermal_scratch_s2'), val_f1=0.6)
    got = thermal.choose_thermal_weights({'weights': 'mine/thermal_scratch_s2/best.pt', 'runs': 'runs'}, str(tmp_path))
    assert got['weights'] == w and got['mode'] == 'path' and got['val_f1'] == pytest.approx(0.6)
    gone = thermal.choose_thermal_weights({'weights': 'nope/best.pt'}, str(tmp_path))
    assert gone['weights'] is None and 'does not exist' in gone['reason']
    none = thermal.choose_thermal_weights({'weights': 'auto', 'runs': 'runs'}, str(tmp_path))
    assert none['weights'] is None and 'thermal_*_s*/best.pt' in none['reason']


def test_gui_config_defaults_and_demo_block():
    d = thermal.gui_config({})
    assert d['enabled'] is True and d['weights'] == 'auto' and d['min_side'] == 16
    assert thermal.gui_config({'thermal': {'enabled': False}})['enabled'] is False
    import yaml
    with open(os.path.join(ROOT, 'configs', 'demo.yaml')) as fh:
        demo = yaml.safe_load(fh)
    with open(os.path.join(ROOT, 'configs', 'E13.yaml')) as fh:
        e13 = yaml.safe_load(fh)
    t = thermal.gui_config(demo)
    # crops exactly as E13 trained them
    assert (t['crop'], t['pad'], t['min_side']) == (e13['object']['crop'], e13['object']['pad'],
                                                    e13['object']['min_short_side'])
    assert set(t['proposal_classes']) <= set(e13['object']['classes'])


# ---------------------------------------------------------------- proposals: person / bicycle option

class _FakeDetector:
    """Stands in for the COCO Faster R-CNN: person, bicycle, car, dog, truck."""
    def __call__(self, imgs):
        boxes = torch.tensor([[10, 10, 40, 90], [100, 50, 160, 100], [200, 60, 300, 120], [320, 60, 360, 100],
                              [400, 50, 500, 130]], dtype=torch.float32)
        return [{'boxes': boxes, 'labels': torch.tensor([1, 2, 3, 18, 8]),
                 'scores': torch.tensor([0.9, 0.8, 0.95, 0.99, 0.7])}]


def test_proposals_person_bicycle_option_is_additive(monkeypatch):
    monkeypatch.setattr(P, 'load_detector', lambda device='cpu', input_min_size=None: _FakeDetector())
    img = np.zeros((200, 600, 3), np.uint8)
    veh = P.detector_proposals(img)                                   # image / video tabs: unchanged default
    assert sorted(veh['proposal_label']) == ['car', 'truck']
    th = P.thermal_proposals(img)
    assert sorted(th['proposal_label']) == ['bicycle', 'car', 'person']
    assert sorted(P.thermal_proposals(img, classes=('person',))['proposal_label']) == ['person']
    assert P.COCO_ROAD_USERS[1] == 'person' and 1 not in P.COCO_VEHICLES


# ---------------------------------------------------------------- pure pipeline pieces

def test_input_notes_gray_colour_raw_and_size():
    g = gray_frame()
    assert [k for k, _ in thermal.input_notes(g)] == ['ok']
    assert [k for k, _ in thermal.input_notes(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))] == ['ok']
    rgb = np.random.default_rng(1).integers(0, 255, (512, 640, 3), dtype=np.uint8)
    kinds = dict(thermal.input_notes(rgb))
    assert 'warn' in kinds and 'COLOUR' in kinds['warn']
    raw16 = (g.astype(np.uint16) * 64)
    assert any(k == 'info' and 'uint16' in t for k, t in thermal.input_notes(raw16))
    assert any('320x256' in t for _, t in thermal.input_notes(g[::2, ::2]))


def test_analyze_frame_without_model_and_with_bad_input():
    res = thermal.analyze_frame(gray_frame(), None, None, None, thermal.gui_config({}))
    assert res['overlay'].shape == (512, 640, 3) and len(res['table']) == 0 and res['n_proposals'] == 0
    bad = thermal.analyze_frame(None, None, None, None, thermal.gui_config({}))
    assert bad['overlay'] is None and bad['notes'][0][0] == 'bad'
    odd = thermal.analyze_frame(np.zeros((4, 4, 2), np.uint8), None, None, None, thermal.gui_config({}))
    assert odd['overlay'] is None and 'unsupported shape' in odd['notes'][0][1]


def test_analyze_frame_skips_small_boxes_and_classifies(tmp_path):
    w = make_ckpt(str(tmp_path / 'thermal_scratch_s0'))
    classify, classes = thermal.load_thermal_classifier(w)
    props = pd.DataFrame({'x': [100.0, 300.0, 5.0], 'y': [200.0, 250.0, 5.0], 'width': [40.0, 120.0, 10.0],
                          'height': [100.0, 70.0, 30.0], 'proposal_label': ['person', 'car', 'person'],
                          'proposal_score': [0.9, 0.8, 0.7]})
    res = thermal.analyze_frame(gray_frame(), classify, classes, lambda img3: props, thermal.gui_config({}))
    assert res['n_proposals'] == 3 and res['n_small'] == 1 and len(res['table']) == 2
    assert list(res['table'].columns) == thermal.THERMAL_COLS
    assert set(res['table']['status']) <= {'processed', 'rejected: background'}
    assert set(res['table']['predicted_class']) <= set(CLASSES)
    assert sum(thermal.class_counts(res['table']).values()) == 2


# ---------------------------------------------------------------- UI pieces

def test_cards_and_kpis_render():
    missing = ui_c.thermal_model_card_html({'weights': None, 'reason': 'no runs/thermal_*_s*/best.pt found'})
    assert 'Thermal model not installed' in missing and 'driver.py download' in missing and 'driver.py unpack' in missing
    assert 'data-state="missing"' in missing
    ready = ui_c.thermal_model_card_html({'weights': 'runs/thermal_finetune_s0/best.pt', 'run': 'thermal_finetune_s0',
                                          'val_f1': 0.8123, 'mode': 'auto', 'candidates': [{}, {}]})
    assert 'Thermal model ready' in ready and '0.812' in ready and '2 runs' in ready
    assert 'Training results not installed yet' in ui_c.thermal_model_details_html(None, None)
    req = ui_c.thermal_requirements_html()
    for s in ('640&times;512', 'RGB photos are not valid', 'Lanes, signs, distances and speed',
              'Bicycles: few test examples'):
        assert s in req, s
    assert 'Local only' not in req and 'commercial' not in req     # the old usage-rules card was removed from the UI (2026-12-23)
    idle = kpi.thermal_kpis('')
    assert [c['label'] for c in idle] == ['People', 'Bicycles', 'Cars', 'Time'] and all(c['tone'] == 'idle' for c in idle)


def test_e13_scores_read_for_the_model_tab(tmp_path):
    assert thermal.e13_test_scores(str(tmp_path / 'missing.json')) is None
    s = {'finetune': {'accuracy': {'mean': 0.9, 'std': 0.01, 'n': 3}, 'macro_f1': {'mean': 0.8, 'std': 0.02, 'n': 3},
                      'f1_person': {'mean': 0.85, 'std': 0.01, 'n': 3}}}
    p = tmp_path / 'metrics.json'
    p.write_text(json.dumps({'classes': CLASSES, 'seed_summary': s, 'n_test': 1234, 'low_support_classes': ['bicycle'],
                             'test_images': {'label': 'image test', 'n': 99, 'seed_summary': s}}))
    sc = thermal.e13_test_scores(str(p))
    assert [x['set'] for x in sc['sets']] == ['test', 'test_images'] and sc['low_support'] == ['bicycle']
    h = ui_c.thermal_model_details_html({'weights': 'w.pt', 'reason': 'r'}, sc)
    assert 'E13 test' in h and '0.800' in h and 'never on these numbers' in h and 'bicycle' in h


def test_thermal_css_is_light_and_wired():
    css = theme.css()
    with open(os.path.join(ROOT, 'rsa', 'gui', 'static', 'thermal.css')) as fh:
        tc = fh.read()
    assert tc.strip() in css
    rules = re.findall(r'([^{}]+)\{([^{}]*)\}', re.sub(r'/\*.*?\*/', '', tc, flags=re.S))
    assert rules and not any('backdrop-filter' in body for _, body in rules)
    assert not re.search(r'@media|@keyframes|@property|@supports', tc)
    endless = [sel for sel, body in rules if 'infinite' in body]
    assert endless and all('rsa-busy-thermal' in part for sel in endless for part in sel.split(','))


# ---------------------------------------------------------------- app handler (gradio)

gr = pytest.importorskip('gradio')
warnings.filterwarnings('ignore')
from rsa.gui import image_tab, layout, model_cache, settings, thermal_tab  # noqa: E402


@pytest.fixture
def no_weights(tmp_path, monkeypatch):
    monkeypatch.setitem(thermal_tab.THERMAL_CFG, 'runs', str(tmp_path / 'empty_runs'))
    monkeypatch.setitem(thermal_tab.THERMAL_CFG, 'metrics', str(tmp_path / 'no_metrics.json'))
    return tmp_path


@pytest.fixture
def dummy_weights(tmp_path, monkeypatch):
    make_ckpt(str(tmp_path / 'runs' / 'thermal_finetune_s0'), val_f1=0.5)
    monkeypatch.setitem(thermal_tab.THERMAL_CFG, 'runs', str(tmp_path / 'runs'))
    monkeypatch.setitem(thermal_tab.THERMAL_CFG, 'metrics', str(tmp_path / 'no_metrics.json'))
    return tmp_path


def _fake_props(img3, classes=None, **kw):
    return pd.DataFrame({'x': [100.0, 300.0], 'y': [200.0, 250.0], 'width': [40.0, 120.0], 'height': [100.0, 70.0],
                         'proposal_label': ['person', 'car'], 'proposal_score': [0.9, 0.8]})


def test_model_missing_state_does_not_raise(no_weights):
    tmp = no_weights
    out = thermal_tab.on_thermal(None)
    assert out[0] is None and 'Thermal model not installed' in out[7] and 'Training results not installed' in out[8]
    p = str(tmp / 'frame.png')
    cv2.imwrite(p, gray_frame())
    out = thermal_tab.on_thermal(p, 'detector', 'inferno', True, None)
    overlay, orig, status, table, timings, files, manual, card, details = out
    assert overlay.shape == (512, 640, 3) and orig.shape == (512, 640, 3) and len(table) == 0
    assert 'Thermal model:</b> not installed' in status and 'data-state="missing"' in card
    assert any(f.endswith('thermal_overlay.png') for f in files)
    cards = kpi.thermal_kpis(status, table, timings)
    assert [c['value'] for c in cards[:3]] == ['—'] * 3 and cards[0]['sub'] == 'Model not installed'
    assert cards[3]['tone'] == 'accent'
    assert 'Thermal model not installed' in thermal_tab.thermal_model_ui()[0]
    assert 'data-state="done"' in thermal_tab.thermal_kpi_ui(status, table, timings)


def test_handler_end_to_end_synthetic_gray(dummy_weights, monkeypatch):
    monkeypatch.setattr(P, 'thermal_proposals', _fake_props)
    thermal_tab._THERMAL_PROPS.clear()
    p = str(dummy_weights / 'frame.png')
    cv2.imwrite(p, gray_frame())
    seams_before, props_before = dict(model_cache._SEAM_CACHE), dict(model_cache._PROP_CACHE)
    overlay, orig, status, table, timings, files, manual, card, details = thermal_tab.on_thermal(p, 'detector', 'turbo', True,
                                                                                        None)
    assert overlay.shape == (512, 640, 3) and len(table) == 2 and set(table['status']) <= {'processed',
                                                                                            'rejected: background'}
    assert 'Thermal model:</b> thermal_finetune_s0' in status and 'Objects (thermal CNN)' in status
    assert 'Not in this tab' in status and 'Thermal model ready' in card and 'thermal_finetune_s0' in details
    assert {os.path.basename(f) for f in files} == {'thermal_overlay.png', 'thermal_boxes.csv'}
    assert len(pd.read_csv([f for f in files if f.endswith('.csv')][0])) == 2
    assert len(manual) == 2                                            # detector boxes copied to the manual table
    st = set(timings['stage'])
    assert {'thermal.proposals', 'thermal.classify', 'gui.thermal_total'} <= st
    cards = kpi.thermal_kpis(status, table, timings)
    assert sum(int(c['value']) for c in cards[:3]) == int((table['status'] == 'processed').sum())
    # separate from the Image tab: its model and proposal caches are untouched
    assert dict(model_cache._SEAM_CACHE) == seams_before and dict(model_cache._PROP_CACHE) == props_before
    # manual boxes: no detector call at all
    monkeypatch.setattr(P, 'thermal_proposals', lambda *a, **k: pytest.fail('detector called'))
    out = thermal_tab.on_thermal(p, 'manual', 'gray', False, image_tab.boxes_frame([(10, 10, 50, 60)]))
    assert len(out[3]) == 1 and out[3]['proposal_label'].iloc[0] == 'manual'
    assert 'manual box' in out[2] and kpi.thermal_kpis(out[2], out[3], out[4])[3]['sub'] == 'End to end'
    empty = thermal_tab.on_thermal(p, 'manual', 'gray', False, image_tab.boxes_frame([]))
    assert len(empty[3]) == 0 and 'no boxes yet' in empty[2]


def test_rgb_input_gives_a_warning(dummy_weights, monkeypatch):
    monkeypatch.setattr(P, 'thermal_proposals', _fake_props)
    rgb = np.zeros((360, 480, 3), np.uint8)
    rgb[:, :160] = (40, 90, 200)
    rgb[:, 160:320] = (60, 200, 80)
    rgb[:, 320:] = (220, 120, 30)
    p = str(dummy_weights / 'photo.png')
    cv2.imwrite(p, rgb)
    out = thermal_tab.on_thermal(p, 'detector', 'inferno', True, None)
    status = out[2]
    assert 'data-kind="warn"' in status and 'COLOUR image' in status and 'RGB photo' in status
    assert ('warn', ) == tuple(k for k, t in kpi.badges(status) if t.startswith('Input'))
    assert np.array_equal(out[1], cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))        # Original shows the photo as dropped


@pytest.mark.skipif(not SAMPLES, reason='data/flir_samples (FLIR ADAS v2 test frames of the repository) not present')
def test_handler_end_to_end_on_a_flir_sample(dummy_weights):
    hub = os.path.join(torch.hub.get_dir(), 'checkpoints')
    if not glob.glob(os.path.join(hub, 'fasterrcnn_resnet50_fpn_v2_coco-*.pth')):
        pytest.skip('COCO detector weights not in the torch cache (offline)')
    path = next(p for p in SAMPLES if 'SCiKdG3MqZfiE292B' in p) if any('SCiKdG3MqZfiE292B' in p for p in SAMPLES) \
        else SAMPLES[0]
    overlay, orig, status, table, timings, files, manual, card, details = thermal_tab.on_thermal(path, 'detector', 'inferno',
                                                                                        True, None)
    assert overlay.shape == (512, 640, 3) and orig.shape == (512, 640, 3)
    assert 'single-channel thermal frame' in status and 'data-kind="bad"' not in status
    assert len(table) >= 1 and set(table['proposal_label']) <= {'person', 'bicycle', 'car'}
    assert (np.minimum(table['width'], table['height']) >= 16).all()
    assert set(table['predicted_class']) <= set(CLASSES)


def _tab_ids(demo):
    return {getattr(b, 'elem_id', None) for b in demo.blocks.values()}


def test_thermal_tab_present_and_hidden_by_config(monkeypatch):
    demo = layout.build_ui()
    assert 'rsa-tab-thermal' in _tab_ids(demo)
    names = [getattr(bf.fn, '__name__', '') for bf in demo.fns.values()]
    assert names.count('thermal_kpi_ui') == names.count('on_thermal') >= 5
    for bf in demo.fns.values():
        if getattr(bf.fn, '__name__', '') == 'on_thermal':
            assert len(bf.inputs) == 5 and len(bf.outputs) == 9
    off = copy.deepcopy(settings.BASE_CFG)
    off['thermal'] = dict(off.get('thermal') or {}, enabled=False)
    monkeypatch.setattr(settings, 'BASE_CFG', off)
    demo2 = layout.build_ui()
    assert 'rsa-tab-thermal' not in _tab_ids(demo2)
    names2 = [getattr(bf.fn, '__name__', '') for bf in demo2.fns.values()]
    assert 'on_thermal' not in names2 and 'thermal_model_ui' not in names2
    # the Image and Video tabs are wired exactly as with the tab: the only extra handlers are the thermal ones
    # (plus Gradio's own example loader when data/flir_samples exists)
    from collections import Counter
    extra = Counter(names) - Counter(names2)
    assert not Counter(names2) - Counter(names)
    # the thermal Stop button adds its notice (on_analysis_stopped) and Gradio's cancel step (fn None, name '')
    assert set(extra) <= {'on_thermal', 'thermal_kpi_ui', 'thermal_model_ui', 'load_example', 'on_analysis_stopped', ''}
    assert extra['on_analysis_stopped'] == 1 and extra[''] == 1
    assert extra['load_example'] == (1 if thermal_tab.thermal_samples() else 0)
