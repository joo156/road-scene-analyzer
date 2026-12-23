"""Tests for the Kaggle kit of E13 (tools/kaggle): bundle contents, kernel metadata, results unpacking."""
import importlib.util
import json
import os
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KIT = os.path.join(ROOT, 'tools', 'kaggle')


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def kit():
    import sys
    sys.path.insert(0, KIT)
    mb = _load('make_bundle', os.path.join(KIT, 'make_bundle.py'))
    drv = _load('kaggle_driver', os.path.join(KIT, 'driver.py'))
    return mb, drv


def _fake_project(tmp_path):
    """A minimal project tree with the folders make_bundle reads."""
    for d in ('rsa', 'configs', 'tests', 'tools/kaggle/kernel', 'splits', 'runs/object_cnn_noaug_s0', 'data/flir',
              'cache', 'runs/other_s0', '.git', 'rsa/__pycache__'):
        os.makedirs(tmp_path / d, exist_ok=True)
    for f, txt in {'main.py': 'print(1)\n', 'requirements.txt': 'numpy\n', 'rsa/pipeline.py': '#\n',
                   'rsa/__pycache__/data.cpython-311.pyc': 'x', 'configs/E13.yaml': 'name: E13\n',
                   'tests/test_x.py': '#\n', 'tools/kaggle/kernel/train_thermal.py': '#\n', 'splits/bdd_val.txt': 'a\n',
                   'runs/object_cnn_noaug_s0/bias.json': '{}', 'runs/other_s0/best.pt': 'no', 'data/flir/x.jpg': 'no',
                   'cache/thermal_crops_train.npz': 'no', '.git/HEAD': 'no'}.items():
        (tmp_path / f).write_text(txt)
    real = tmp_path / 'weights_elsewhere.pt'
    real.write_bytes(b'weights')
    os.symlink(real, tmp_path / 'runs/object_cnn_noaug_s0/best.pt')     # the weights are a symlink in this fake project
    return tmp_path


def test_bundle_contents_follow_symlink_and_exclude_data(kit, tmp_path):
    mb, _ = kit
    root = _fake_project(tmp_path / 'proj')
    info = mb.build(str(tmp_path / 'out'), 'someone', root=str(root))
    with zipfile.ZipFile(info['zip']) as z:
        names = set(z.namelist())
        assert z.read('rsa_bundle/runs/object_cnn_noaug_s0/best.pt') == b'weights'
    expect = {'rsa_bundle/main.py', 'rsa_bundle/requirements.txt', 'rsa_bundle/rsa/pipeline.py', 'rsa_bundle/configs/E13.yaml',
              'rsa_bundle/tests/test_x.py', 'rsa_bundle/tools/kaggle/kernel/train_thermal.py',
              'rsa_bundle/splits/bdd_val.txt', 'rsa_bundle/runs/object_cnn_noaug_s0/best.pt',
              'rsa_bundle/runs/object_cnn_noaug_s0/bias.json'}
    assert names == expect
    meta = json.load(open(tmp_path / 'out' / 'dataset-metadata.json'))
    assert meta['id'] == 'someone/rsa-code-bundle'
    os.remove(root / 'runs/object_cnn_noaug_s0/best.pt')
    with pytest.raises(SystemExit):
        mb.build(str(tmp_path / 'out2'), 'someone', root=str(root))


def test_kernel_metadata_template_and_fill(kit, tmp_path, monkeypatch):
    _, drv = kit
    tpl = json.load(open(os.path.join(KIT, 'kernel', 'kernel-metadata.json')))
    assert tpl['enable_gpu'] is True and tpl['enable_internet'] is False and tpl['is_private'] is True
    assert tpl['code_file'] == 'train_thermal.py' and tpl['kernel_type'] == 'script'
    assert 'samdazel/teledyne-flir-adas-thermal-dataset-v2' in tpl['dataset_sources']
    monkeypatch.setattr(drv, 'DIST', str(tmp_path))
    d, meta = drv.kernel_dir('alice')
    assert meta['id'] == 'alice/rsa-thermal-e13'
    assert meta['dataset_sources'] == ['alice/rsa-code-bundle', 'samdazel/teledyne-flir-adas-thermal-dataset-v2']
    assert os.path.exists(os.path.join(d, 'train_thermal.py'))
    assert json.load(open(os.path.join(d, 'kernel-metadata.json')))['id'] == 'alice/rsa-thermal-e13'


def _results_zip(path, epochs=30, seeds='[0, 1, 2]', extra=()):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('runs/E13/metrics.json', '{}')
        z.writestr('runs/E13/config_used.yaml', f'train:\n  object: {{epochs: {epochs}}}\nseeds: {seeds}\n')
        z.writestr('runs/E13/kaggle_logs/prep.log', 'log')
        z.writestr('runs/thermal_finetune_s0/best.pt', 'w')
        z.writestr('splits/flir_test.txt', 'a\n')
        z.writestr('cache/thermal_counts.json', '{}')
        for n in extra:
            z.writestr(n, 'evil')
    return path


def test_unpack_only_expected_files(kit, tmp_path):
    _, drv = kit
    zp = _results_zip(str(tmp_path / 'r.zip'), extra=('configs/E13.yaml', '../escape.txt', 'rsa/pipeline.py',
                                                       'cache/thermal_crops_train.npz'))
    proj = tmp_path / 'proj'
    proj.mkdir()
    done, skipped = drv.unpack(zp, root=str(proj))
    assert sorted(done) == ['cache/thermal_counts.json', 'runs/E13/config_used.yaml', 'runs/E13/kaggle_logs/prep.log',
                            'runs/E13/metrics.json', 'runs/thermal_finetune_s0/best.pt', 'splits/flir_test.txt']
    assert set(skipped) == {'configs/E13.yaml', '../escape.txt', 'rsa/pipeline.py', 'cache/thermal_crops_train.npz'}
    assert not (tmp_path / 'escape.txt').exists() and not (proj / 'configs').exists()


def test_unpack_refuses_quick_results(kit, tmp_path):
    _, drv = kit
    proj = tmp_path / 'proj'
    proj.mkdir()
    with pytest.raises(SystemExit, match='quick'):
        drv.unpack(_results_zip(str(tmp_path / 'q.zip'), epochs=2, seeds='[0, 1]'), root=str(proj))
    done, _ = drv.unpack(str(tmp_path / 'q.zip'), root=str(proj), allow_quick=True)
    assert 'runs/E13/metrics.json' in done


def test_driver_dry_run_prints_commands(kit, tmp_path, monkeypatch, capsys):
    _, drv = kit
    monkeypatch.setattr(drv, 'DIST', str(tmp_path))
    monkeypatch.setattr(drv.make_bundle, 'build', lambda out, user: {'zip': os.path.join(out, 'rsa_bundle.zip'),
                                                                     'dataset_id': f'{user}/rsa-code-bundle'})
    drv.main(['all', '--dry-run', '--user', 'bob', '--kaggle', 'kaggle'])
    out = capsys.readouterr().out
    assert '$ kaggle datasets create -p' in out
    assert '$ kaggle kernels push -p' in out and '--accelerator NvidiaTeslaT4' in out
    assert '$ kaggle kernels status bob/rsa-thermal-e13' in out
    assert '$ kaggle kernels output bob/rsa-thermal-e13' in out
