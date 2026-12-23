"""Tests for the thermal experiment E13: FLIR ADAS v2 prep (rsa/data/flir.py), fine-tune init (rsa/training.py),
thermal helpers (rsa/thermal.py) and the E13 runner (main.py), on a micro fake FLIR tree."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

import main
from rsa import data as D
from rsa import models, thermal, training
from rsa.experiments import common
from tests.helpers.fake_data import make_fake_flir

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLASSES = ['background', 'person', 'bicycle', 'car']


def e13_cfg(flir_root, out):
    """configs/E13.yaml pointed at a fake FLIR tree, with cache / splits / runs under out."""
    with open(os.path.join(ROOT, 'configs', 'E13.yaml')) as fh:
        cfg = yaml.safe_load(fh)
    cfg['paths'].update(flir=str(flir_root), cache=str(out / 'cache'), splits=str(out / 'splits'),
                        runs=str(out / 'runs'))
    cfg['device'] = 'cpu'
    return cfg


@pytest.fixture(scope='module')
def flir(tmp_path_factory):
    base = tmp_path_factory.mktemp('flir')
    fake = make_fake_flir(str(base / 'FLIR_ADAS_v2'), frames_per_video=3, seed=3, videos={'train': 4})
    cfg = e13_cfg(base / 'FLIR_ADAS_v2', base / 'out')
    counts = D.prep_flir(cfg, workers=0)
    return {'fake': fake, 'cfg': cfg, 'counts': counts, 'base': base}


def _split_lists(cfg):
    d = cfg['paths']['splits']
    return {n: open(os.path.join(d, f'flir_{n}.txt')).read().split() for n in D.FLIR_SPLITS}


# ---------------------------------------------------------------- prep

def test_flir_splits_grouped_by_video(flir):
    """train / val = disjoint videos of images_thermal_train; test = video_thermal_test; test_images =
    images_thermal_val; no video in two splits."""
    sp, fake = _split_lists(flir['cfg']), flir['fake']
    assert sorted(sp['train'] + sp['val']) == sorted(fake['images']['train'])
    assert sp['val'] and sp['train']
    assert sp['test'] == sorted(fake['images']['test']) and sp['test_images'] == sorted(fake['images']['val'])
    vids = {s: {D.flir_video_frame(i)[0] for i in ids} for s, ids in sp.items()}
    names = list(vids)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (vids[a] & vids[b]), (a, b)
    assert flir['counts']['group_check'] == {'overlap': {}, 'removed': {}}
    assert flir['counts']['videos'] == {'train': 3, 'val': 1, 'test': 2, 'test_images': 2}


def test_flir_class_mapping_and_crop_counts(flir):
    """Positives = FLIR person / bike / car boxes with short side >= 24, mapped to the project's class
    indices (bike -> bicycle); motor and bus are never positives; one hard (sign) and up to one random
    background per decoded frame."""
    cfg, fake = flir['cfg'], flir['fake']
    sp = _split_lists(cfg)
    mapping = {'person': 'person', 'bike': 'bicycle', 'car': 'car'}
    all_boxes = [b for s in fake['boxes'].values() for b in s]
    for split in D.FLIR_SPLITS:
        z = D.load_npz(os.path.join(cfg['paths']['cache'], f'thermal_crops_{split}.npz'))
        ids = set(sp[split])
        boxes = [b for b in all_boxes if b[0] in ids]
        expect = {c: 0 for c in CLASSES}
        for _, name, x, y, w, h in boxes:
            if name in mapping and min(w, h) >= 24:
                expect[mapping[name]] += 1
        got = {c: int((z['y'] == k).sum()) for k, c in enumerate(CLASSES)}
        assert {c: got[c] for c in CLASSES[1:]} == {c: expect[c] for c in CLASSES[1:]}, split
        assert int((z['kind'] == D.KIND_HARD_BG).sum()) == len(ids)     # every fake frame has one free sign
        assert 0 < int((z['kind'] == D.KIND_BG).sum()) <= len(ids)
        assert got['background'] == int((z['kind'] != D.KIND_POS).sum())
        c = flir['counts'][split]
        assert c['saved_counts'] == got and c['true_counts']['person'] == expect['person']
        assert c['dropped_small']['person'] == sum(1 for b in boxes if b[1] == 'person' and min(b[4], b[5]) < 24)
        assert c['flir_box_counts'].get('motor', 0) > 0                 # motorcycles exist but are not a class
        assert z['x'].shape[1:] == (64, 64, 3) and z['x'].dtype == np.uint8
        assert len(z['src']) == len(z['y']) == len(z['tag']) == len(z['video'])
        assert set(z['src']) <= ids


def test_flir_crops_are_gray_replicated_and_backgrounds_avoid_objects(flir):
    z = D.load_npz(os.path.join(flir['cfg']['paths']['cache'], 'thermal_crops_train.npz'))
    x = z['x']
    assert np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 1], x[..., 2])
    # warm objects are drawn at gray >= 170, road <= ~130, signs 140: a random background crop
    # (padded box IoU < 0.1 with every object, motor and bus included) is mostly not object
    bg = x[z['kind'] == D.KIND_BG][..., 0]
    assert len(bg) and np.all((bg >= 165).mean(axis=(1, 2)) < 0.25)
    pos = x[z['kind'] == D.KIND_POS][..., 0]
    assert np.all((pos >= 165).mean(axis=(1, 2)) > 0.1)


def test_flir_daynight_from_index_tags(flir):
    z = D.load_npz(os.path.join(flir['cfg']['paths']['cache'], 'thermal_crops_test.npz'))
    for vid, tag in zip(z['video'], z['tag']):
        assert tag == flir['fake']['daynight'][vid]
    assert flir['counts']['test']['daynight_sources'] == {'index.json': 6}


def test_flir_daynight_frame_tag_spreads_over_its_video(tmp_path):
    """FLIR image folders tag only some frames ('hours'); a video whose tagged frames agree gets the tag on
    every frame, a video with contradicting tags stays unknown on its untagged frames."""
    d = tmp_path / 'images_thermal_val'
    (d / 'data').mkdir(parents=True)
    ims = [{'id': i, 'file_name': f'data/video-{v}-frame-{i:06d}-u{i}.jpg', 'width': 640, 'height': 512,
            'extra_info': {'video_id': v, **({'hours': h} if h else {})}}
           for i, (v, h) in enumerate([('A', 'night'), ('A', None), ('B', 'day'), ('B', 'night'), ('B', None),
                                       ('C', None)])]
    (d / 'coco.json').write_text(json.dumps({'images': ims, 'annotations': [], 'categories': []}))
    imgs, _, info = D.read_flir_split(str(tmp_path), 'images_thermal_val')
    assert list(imgs['daynight']) == ['night', 'night', 'day', 'night', 'unknown', 'unknown']
    assert list(imgs['daynight_source']) == ['frame', 'video', 'frame', 'frame', 'none', 'none']
    assert info['extra_info_keys'] == {'video_id': 6, 'hours': 3}


def test_flir_without_index_json_is_unknown(tmp_path):
    fake = make_fake_flir(str(tmp_path / 'f'), frames_per_video=2, seed=5, daynight=False,
                          videos={'train': 2, 'val': 1, 'test': 1})
    imgs, boxes, info = D.read_flir_split(fake['root'], 'video_thermal_test')
    assert set(imgs['daynight']) == {'unknown'} and info['daynight_sources'] == {'none': 2}
    assert info['extra_info_keys'] == {'video_id': 2} and info['status'] == 'ok'
    assert set(boxes['label']) >= {'person', 'bicycle', 'car', 'motor', 'traffic sign'}
    assert set(boxes.loc[boxes['label'] == 'bicycle', 'flir_label']) == {'bike'}


def test_read_flir_split_missing_and_broken(tmp_path):
    imgs, boxes, info = D.read_flir_split(str(tmp_path), 'images_thermal_val')
    assert info['status'] == 'missing' and imgs.empty and boxes.empty
    (tmp_path / 'images_thermal_val').mkdir()
    (tmp_path / 'images_thermal_val' / 'coco.json').write_text('{not json')
    assert D.read_flir_split(str(tmp_path), 'images_thermal_val')[2]['status'] == 'unreadable'


def test_prep_flir_without_dataset_stops_with_message(tmp_path):
    cfg = e13_cfg(tmp_path / 'nothing', tmp_path)
    with pytest.raises(SystemExit, match='paths.flir'):
        D.prep_flir(cfg, workers=0)


def test_flir_video_frame_and_daynight_value():
    assert D.flir_video_frame('data/video-24ysbPEGoEKKDvRt6-frame-000015-ceXK8kdaSPB6ojqyZ.jpg') == \
        ('24ysbPEGoEKKDvRt6', 15)
    assert D.flir_video_frame('data/video-abc-frame-000001-x.jpg', {'video_id': 'zzz'}) == ('zzz', 1)
    assert D.flir_video_frame('data/odd_name.jpg') == ('odd_name', -1)
    assert D.daynight_value({'video_id': 'x', 'hours': 'Night', 'scene': 'city_street'}) == 'night'
    assert D.daynight_value({'tags': ['fog', 'day', 'city']}) == 'day'
    assert D.daynight_value(['day', 'night']) is None                 # contradictory tags: no guess
    assert D.daynight_value({'attributes': {'timeofday': 'dusk'}}) is None
    assert D.daynight_value(None) is None


def test_flir_daynight_from_index_reads_video_tags(tmp_path):
    p = tmp_path / 'index.json'
    p.write_text(json.dumps({'videos': [{'id': 'v1', 'tags': ['fog', 'night', 'tau2']},
                                        {'id': 'v2', 'tags': ['parking', 'lot']},
                                        {'id': 'v3', 'tags': ['adas', 'day']}],
                             'frames': [{'tags': [], 'videoMetadata': {'videoId': 'v2', 'frameIndex': 1}}]}))
    assert D.flir_daynight_from_index(str(p)) == {'v1': 'night', 'v3': 'day'}
    assert D.flir_daynight_from_index(str(tmp_path / 'missing.json')) == {}


def test_flir_check_groups_protects_test_sets():
    mk = lambda vids: pd.DataFrame({'video_id': vids, 'image_id': [f'{v}{i}' for i, v in enumerate(vids)]})
    images = {'train': mk(['a', 'a', 'b', 'c']), 'val': mk(['c', 'd']), 'test': mk(['d', 'e']),
              'test_images': mk(['b', 'f'])}
    g = D.flir_check_groups(images)
    assert g['overlap'] == {'test&val': ['d'], 'test_images&train': ['b'], 'val&train': ['c']}
    assert g['removed'] == {'val': 1, 'train': 2}
    assert list(images['test']['video_id']) == ['d', 'e'] and list(images['test_images']['video_id']) == ['b', 'f']
    assert list(images['val']['video_id']) == ['c'] and list(images['train']['video_id']) == ['a', 'a']


def test_flir_make_splits_official_mode():
    mk = lambda vids: pd.DataFrame({'video_id': vids, 'image_id': [f'{v}{i}' for i, v in enumerate(vids)]})
    images = {'train': mk(['a', 'b']), 'val': mk(['c']), 'test': mk(['d'])}
    splits, info = D.flir_make_splits(images, {'seed': 0, 'flir': {'val_source': 'official'}})
    assert set(splits) == {'train', 'val', 'test'} and info['videos'] == {'train': 2, 'val': 1, 'test': 1}
    with pytest.raises(ValueError):
        D.flir_make_splits(images, {'seed': 0, 'flir': {'val_source': 'nope'}})


def test_apply_class_cap_is_seeded_and_per_class():
    b = pd.DataFrame({'label': ['car'] * 10 + ['person'] * 4, 'use': [True] * 13 + [False]})
    b1, b2 = b.copy(), b.copy()
    d1 = D.apply_class_cap(b1, {'car': 6, 'person': 6}, seed=0, split='train')
    D.apply_class_cap(b2, {'car': 6, 'person': 6}, seed=0, split='train')
    assert d1 == {'car': 4, 'person': 0}
    assert int(b1.loc[b1.label == 'car', 'use'].sum()) == 6 and b1['use'].equals(b2['use'])
    assert int(b1.loc[b1.label == 'person', 'use'].sum()) == 3


# ---------------------------------------------------------------- fine-tune init

def _save_obj_ckpt(path, classes, seed=0):
    torch.manual_seed(seed)
    m = models.build_model('object_cnn', len(classes))
    models.save_checkpoint(path, m, 'object_cnn', len(classes), {'mean': [0.2] * 3, 'std': [0.3] * 3}, classes)
    return m


def test_init_from_checkpoint_replaces_head_when_classes_differ(tmp_path):
    src = _save_obj_ckpt(str(tmp_path / 'bdd.pt'), models.CLASSES, seed=1)
    torch.manual_seed(2)
    dst = models.build_model('object_cnn', 4)                         # 4 thermal classes, same shape as BDD head
    head_before = dst.head[3].weight.detach().clone()
    info = training.init_from_checkpoint(dst, str(tmp_path / 'bdd.pt'), 'object_cnn', CLASSES)
    assert info['head_replaced'] and info['skipped'] == ['head.3.weight', 'head.3.bias']
    assert torch.equal(dst.features[0][0].weight, src.features[0][0].weight)
    assert torch.equal(dst.features[3][1].running_mean, src.features[3][1].running_mean)
    assert torch.equal(dst.head[3].weight, head_before)               # fresh head kept: classes differ by name
    same = models.build_model('object_cnn', 4)
    info2 = training.init_from_checkpoint(same, str(tmp_path / 'bdd.pt'), 'object_cnn', models.CLASSES)
    assert not info2['head_replaced'] and torch.equal(same.head[3].weight, src.head[3].weight)
    five = models.build_model('object_cnn', 5)
    assert training.init_from_checkpoint(five, str(tmp_path / 'bdd.pt'), 'object_cnn', CLASSES + ['x'])['head_replaced']
    with pytest.raises(ValueError):
        training.init_from_checkpoint(models.build_model('dense', 4), str(tmp_path / 'bdd.pt'), 'dense', CLASSES)


# ---------------------------------------------------------------- thermal helpers

def test_to_thermal_input_variants():
    g = (np.arange(40 * 30) % 256).astype(np.uint8).reshape(30, 40)
    for img in (g, g[:, :, None], np.dstack([g, g, g]), np.dstack([g, g, g, g])):
        out, st = thermal.to_thermal_input(img)
        assert st == 'ok' and out.shape == (30, 40, 3) and out.dtype == np.uint8
        assert np.array_equal(out[..., 0], g) and np.array_equal(out[..., 2], g)
    raw = (np.linspace(1000, 9000, 30 * 40).reshape(30, 40)).astype(np.uint16)
    out, st = thermal.to_thermal_input(raw)
    assert st == 'ok' and out[0, 0, 0] == 0 and out[-1, -1, 0] == 255 and np.array_equal(out[..., 0], out[..., 1])
    assert thermal.to_thermal_input(None) == (None, 'failed: no image')
    assert thermal.to_thermal_input(np.zeros((4, 4, 2), np.uint8))[1].startswith('failed: unsupported shape')
    assert thermal.to_thermal_input(np.zeros(0, np.uint8))[1].startswith('failed')
    shown = thermal.thermal_display(g)
    assert shown.shape == (30, 40, 3) and not np.array_equal(shown[..., 0], shown[..., 2])
    assert thermal.thermal_display(None) is None


def test_load_thermal_classifier_and_classify_boxes(tmp_path):
    _save_obj_ckpt(str(tmp_path / 't.pt'), CLASSES)
    classify, classes = thermal.load_thermal_classifier(str(tmp_path / 't.pt'), 'cpu', temperature=None)
    assert classes == CLASSES
    img3, _ = thermal.to_thermal_input(np.full((100, 120), 90, np.uint8))
    rows = thermal.classify_thermal_boxes(img3, [(10, 10, 30, 40), (0, 0, 0, 5), (500, 500, 10, 10)],
                                          classify, classes)
    assert rows[0]['status'] == 'processed' and rows[0]['predicted_class'] in CLASSES
    assert 0 <= rows[0]['score'] <= 1
    assert [r['status'] for r in rows[1:]] == ['failed', 'failed']


def test_shared_class_metrics():
    yt = ['car', 'car', 'background', 'person', 'background', 'car']
    yp = ['car', 'bus', 'background', 'car', 'car', 'car']
    m = thermal.shared_class_metrics(yt, yp, ['background', 'car'])
    assert m['n'] == 5 and m['n_per_class'] == {'background': 2, 'car': 3}
    assert m['accuracy'] == pytest.approx(3 / 5)
    # car: tp 2, fp 1 (a background), fn 1 (called bus) -> P 2/3, R 2/3; the person crop is not scored
    assert m['per_class']['car']['precision'] == pytest.approx(2 / 3)
    assert m['per_class']['car']['recall'] == pytest.approx(2 / 3)
    assert m['per_class']['background']['precision'] == 1.0 and m['per_class']['background']['recall'] == 0.5
    assert m['macro_f1'] == pytest.approx((2 / 3 + 2 / 3) / 2)


def test_per_video_sign_test_and_group_metrics():
    a = np.array([1, 0, 1, 0, 1, 1, 0, 0], bool)
    b = np.array([1, 1, 1, 1, 1, 0, 0, 0], bool)
    v = np.array(['v1', 'v1', 'v2', 'v2', 'v3', 'v3', 'v4', 'v4'])
    r = thermal.per_video_sign_test(a, b, v)
    assert (r['n_videos'], r['n_b_better'], r['n_a_better'], r['n_tied']) == (4, 2, 1, 1)
    assert r['sign_test_p'] == pytest.approx(1.0)
    g = thermal.group_metrics([0, 1, 1, 0], [0, 1, 0, 0], ['day', 'day', 'night', 'night'], ['background', 'car'])
    assert [x['group'] for x in g] == ['all', 'day', 'night']
    assert g[1]['accuracy'] == 1.0 and g[2]['accuracy'] == 0.5 and g[0]['n'] == 4


# ---------------------------------------------------------------- E13 end to end (tiny)

def test_run_name_thermal():
    assert common.run_name({'model': 'object_cnn', 'data': 'thermal_crops', 'seed': 1, 'init_from': None}) == \
        'thermal_scratch_s1'
    assert common.run_name({'model': 'object_cnn', 'data': 'thermal_crops', 'seed': 0,
                          'init_from': 'runs/object_cnn_noaug_s0/best.pt'}) == 'thermal_finetune_s0'
    assert common.run_name({'model': 'object_cnn', 'augment': False, 'seed': 2}) == 'object_cnn_noaug_s2'


def test_e13_end_to_end_tiny(tmp_path):
    make_fake_flir(str(tmp_path / 'FLIR_ADAS_v2'), frames_per_video=2, seed=7,
                   videos={'train': 3, 'val': 2, 'test': 2})
    cfg = e13_cfg(tmp_path / 'FLIR_ADAS_v2', tmp_path)
    bdd = str(tmp_path / 'bdd_best.pt')
    _save_obj_ckpt(bdd, models.CLASSES)
    with open(str(tmp_path / 'bias.json'), 'w') as fh:
        json.dump({'bias': [0.0, 0.5, -0.5, 0.0], 'classes': models.CLASSES}, fh)
    cfg['paths']['bdd_object_weights'] = bdd
    cfg['arms'] = [{'name': 'scratch', 'init_from': None}, {'name': 'finetune', 'init_from': bdd}]
    cfg['train']['object'].update(epochs=1, batch=16)
    cfg['seeds'] = [0, 1]
    cfg_path = tmp_path / 'E13.yaml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    main.main(['prep', '--which', 'flir', '--config', str(cfg_path)])
    main.main(['exp', str(cfg_path)])
    out = tmp_path / 'runs' / 'E13'
    met = json.load(open(out / 'metrics.json'))
    assert met['classes'] == CLASSES and met['n_test_videos'] == 2
    assert set(met['seed_summary']) == {'scratch', 'finetune'}
    assert met['seed_summary']['scratch']['macro_f1']['n'] == 2
    assert met['domain_gap']['shared_classes'] == ['background', 'car']
    assert [r['mode'] for r in met['domain_gap']['rgb_model']] == ['plain argmax', '+ E5 logit bias (as deployed)']
    assert len(met['paired']['mcnemar_per_seed']) == 2 and met['paired']['per_video_sign_test']['n_videos'] == 2
    assert {r['group'] for r in met['daynight']} >= {'all', 'day', 'night'}
    ti = met['test_images']
    assert ti['n_videos'] == 2 and set(ti['seed_summary']) == {'scratch', 'finetune'}
    for arm in ('scratch', 'finetune'):
        for s in (0, 1):
            rd = tmp_path / 'runs' / f'thermal_{arm}_s{s}'
            assert (rd / 'best.pt').exists() and (rd / 'curves.png').exists()
            meta = json.load(open(rd / 'meta.json'))
            assert meta['classes'] == CLASSES
            assert ('init' in meta) == (arm == 'finetune')
            ck = torch.load(str(rd / 'best.pt'), map_location='cpu', weights_only=True)
            assert ck['classes'] == CLASSES and ck['num_classes'] == 4
    assert met['init']['finetune_s0']['head_replaced'] and met['init']['scratch_s0'] is None
    md = open(out / 'metrics.md').read()
    assert 'domain gap' in md and 'paired comparison' in md and 'day / night' in md and 'image test' in md
    pred = pd.read_csv(out / 'predictions_test.csv')
    assert len(pred) == met['n_test'] and {'pred_scratch_s0', 'pred_finetune_s1', 'video'} <= set(pred.columns)
    assert (out / 'confusion_test_finetune_s1.png').exists() and (out / 'confusion_test_images_scratch_s0.png').exists()
    # a second exp reuses every run (no retraining) and gives the same numbers
    main.main(['exp', str(cfg_path)])
    assert json.load(open(out / 'metrics.json'))['seed_summary'] == met['seed_summary']


def test_checkpoint_npz_roundtrip(tmp_path):
    src = _save_obj_ckpt(str(tmp_path / 'best.pt'), CLASSES, seed=4)
    thermal.export_checkpoint_npz(str(tmp_path / 'best.pt'))
    os.remove(tmp_path / 'best.pt')
    p = thermal.rebuild_checkpoint_from_npz(str(tmp_path))
    model, ck = models.load_checkpoint(p, 'cpu')
    assert ck['classes'] == CLASSES and ck['normalize'] == {'mean': [0.2] * 3, 'std': [0.3] * 3}
    for k, v in src.state_dict().items():
        assert torch.equal(model.state_dict()[k], v), k
