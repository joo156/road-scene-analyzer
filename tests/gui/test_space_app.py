"""The Hugging Face Space entry point (tools/deploy/space_app.py) and the Space build (tools/deploy/build_space.py).

space_app builds the project's own UI (rsa.gui.layout.build_ui) and locks it for a public page before launch; the
project's build_ui() itself must stay exactly as it is (local app unchanged). gradio is imported, nothing is
launched; the build test writes only into a temporary folder inside dist/ and removes it.
"""
import asyncio
import importlib.util
import os
import shutil
import uuid
import warnings

import pytest

gr = pytest.importorskip('gradio')
warnings.filterwarnings('ignore')
from gradio.state_holder import SessionState  # noqa: E402

from rsa.gui import layout  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PATH_LABELS = ('Pipeline config', 'Lane CNN weights', 'Object CNN weights', 'Sign reference folder')
DEFAULTS = ['configs/demo.yaml', 'runs/lane_cnn_s0/best.pt', 'runs/object_cnn_noaug_s0/best.pt',
            'annotations/ref_signs']
# handlers that receive the path fields: name -> (index of the first path input, number of path inputs)
PATH_HANDLERS = {'analyze_ui_g': (9, 4), 'load_example_g': (8, 4), 'on_video_g': (10, 4), 'on_stages': (3, 3),
                 'on_box_select': (2, 1), 'on_explain': (3, 1)}


def _load(name):
    path = os.path.join(ROOT, 'tools', 'deploy', f'{name}.py')
    spec = importlib.util.spec_from_file_location(f'rsa_deploy_{name}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def space():
    return _load('space_app')


def _blocks(demo, cls, label=None):
    return [b for b in demo.blocks.values() if isinstance(b, cls) and (label is None or b.label == label)]


def _one(demo, cls, label):
    found = _blocks(demo, cls, label)
    assert len(found) == 1, (cls.__name__, label, len(found))
    return found[0]


def _fns(demo, name):
    return [bf for bf in demo.fns.values() if getattr(bf.fn, '__name__', '') == name]


def _save_buttons(demo):
    return [b for b in _blocks(demo, gr.Button) if b.value == 'Save camera YAML']


def _run(demo, bf, inputs):
    return asyncio.run(demo.process_api(block_fn=bf, inputs=inputs, state=SessionState(demo)))


def test_project_build_ui_is_unchanged():
    """The local app: editable path fields read by the handlers, three devices, Save wired, 2000 frames, default queue."""
    demo = layout.build_ui()
    texts = [_one(demo, gr.Textbox, lab) for lab in PATH_LABELS]
    assert [t.value for t in texts] == DEFAULTS and all(t.interactive is None for t in texts)
    device = _one(demo, gr.Dropdown, 'Inference device')
    assert device.interactive is None and [v for _, v in device.choices] == ['cpu', 'auto', 'mps']
    save = _save_buttons(demo)
    assert len(save) == 1 and save[0].visible is True and len(_fns(demo, 'on_save_camera')) == 1
    v_max = _one(demo, gr.Slider, 'Max frames to process')
    assert (v_max.minimum, v_max.maximum, v_max.value) == (20, 2000, 300)
    assert demo._queue.max_size is None
    for name, (i, n) in PATH_HANDLERS.items():
        fns = _fns(demo, name)
        assert fns, name
        want = texts[:n] if n > 1 else [texts[2]]     # Grad-CAM handlers get only the object weights
        for bf in fns:
            assert all(a is b for a, b in zip(bf.inputs[i:i + n], want, strict=True)), name


def test_lock_for_public_locks_the_risky_controls(space):
    demo = layout.build_ui()
    n_fns = len(demo.fns)
    assert space.lock_for_public(demo) is demo
    assert len(demo.fns) == n_fns                    # no event added or removed
    texts = [_one(demo, gr.Textbox, lab) for lab in PATH_LABELS]
    assert all(t.interactive is False for t in texts) and [t.value for t in texts] == DEFAULTS
    device = _one(demo, gr.Dropdown, 'Inference device')
    assert device.interactive is False and device.choices == [('cpu', 'cpu')] and device.value == 'cpu'
    save = _save_buttons(demo)
    assert len(save) == 1 and save[0].visible is False
    assert not _fns(demo, 'on_save_camera') and len(_fns(demo, 'save_camera_disabled')) == 1
    assert not [h for h in _blocks(demo, gr.HTML) if 'camera_custom.yaml' in str(h.value) and h.visible is not False]
    v_max = _one(demo, gr.Slider, 'Max frames to process')
    assert (v_max.maximum, v_max.value) == (space.MAX_FRAMES, space.DEFAULT_FRAMES) == (150, 100)
    eta = [m for m in _blocks(demo, gr.Markdown) if 'rsa-eta' in (m.elem_classes or [])]
    assert len(eta) == 1 and '100 frames' in eta[0].value
    assert demo._queue.max_size == 20 and demo._queue.default_concurrency_limit == 1 and demo.api_open is False


def test_handlers_read_server_side_copies_of_the_paths(space):
    demo = space.lock_for_public(layout.build_ui())
    texts = [_one(demo, gr.Textbox, lab) for lab in PATH_LABELS]
    for name, (i, n) in PATH_HANDLERS.items():
        fns = _fns(demo, name)
        assert fns, name
        for bf in fns:
            ins = bf.inputs[i:i + n]
            assert all(isinstance(b, gr.State) for b in ins), name
            assert not any(b is t for b in bf.inputs for t in texts), name
            want = DEFAULTS[:n] if n > 1 else [DEFAULTS[2]]
            assert [b.value for b in ins] == want, name
    cfg = demo.get_config_file()                    # the page config knows the new inputs
    ids = {c['id'] for c in cfg['components']}
    assert all(i in ids for dep in cfg['dependencies'] for i in dep['inputs'])


def test_a_crafted_request_cannot_change_paths_device_or_video_length(space):
    """What a request sends for a locked field is ignored (State) or rejected (dropdown choices, slider maximum)."""
    demo = space.lock_for_public(layout.build_ui())
    seen = {}

    def spy_explain(img, ex, idx, obj_w):
        seen['obj_w'] = obj_w
        return None, ''
    bf = _fns(demo, 'on_explain')[0]
    bf.fn = spy_explain
    _run(demo, bf, [None, {}, None, '/etc/passwd'])
    assert seen['obj_w'] == 'runs/object_cnn_noaug_s0/best.pt'

    calls = []
    stages = _fns(demo, 'on_stages')[0]
    stages.fn = lambda *a: calls.append(a) or (None, None, None, None)
    vals = [float(s.value) for s in stages.inputs[7:]]
    with pytest.raises(Exception, match='not in the list of choices'):
        _run(demo, stages, [None, True, None, 'x.yaml', 'x.pt', 'y.pt', 'mps', *vals])
    assert not calls
    _run(demo, stages, [None, True, None, '/tmp/a.yaml', '/tmp/b.pt', '/tmp/c.pt', 'cpu', *vals])
    assert calls[-1][3:7] == ('configs/demo.yaml', 'runs/lane_cnn_s0/best.pt', 'runs/object_cnn_noaug_s0/best.pt',
                              'cpu')

    video_calls = []
    video = _fns(demo, 'on_video_g')[0]
    video.fn = lambda *a, **k: video_calls.append(a) or (None, None, '', None, '')
    v_ins = [None if isinstance(b, gr.Video) else b.value for b in video.inputs]
    assert video.inputs[3].label == 'Max frames to process'
    v_ins[3] = 2000                                   # max frames above the public cap
    with pytest.raises(Exception, match='150'):
        _run(demo, video, v_ins)
    assert not video_calls
    v_ins[3] = 150
    _run(demo, video, v_ins)
    assert len(video_calls) == 1 and video_calls[0][3] == 150


def test_save_camera_is_disabled(space, tmp_path, monkeypatch):
    from rsa.gui import image_tab
    target = tmp_path / 'camera_custom.yaml'
    monkeypatch.setattr(image_tab, 'CUSTOM_CAMERA', str(target))
    demo = space.lock_for_public(layout.build_ui())
    bf = _fns(demo, 'save_camera_disabled')[0]
    out = _run(demo, bf, [float(s.value) for s in bf.inputs])
    assert 'turned off' in str(out['data'][0]) and not target.exists()


def test_cpu_quota_reads_cgroup_v2_and_v1(space, tmp_path):
    v2 = tmp_path / 'cpu.max'
    v1 = tmp_path / 'v1'
    v1.mkdir()
    assert space.cpu_quota(str(v2), str(v1)) is None                 # no cgroup files (a laptop)
    v2.write_text('200000 100000\n')
    assert space.cpu_quota(str(v2), str(v1)) == 2
    v2.write_text('max 100000\n')
    assert space.cpu_quota(str(v2), str(v1)) is None
    (v1 / 'cpu.cfs_quota_us').write_text('400000')
    (v1 / 'cpu.cfs_period_us').write_text('100000')
    assert space.cpu_quota(str(tmp_path / 'none'), str(v1)) == 4
    (v1 / 'cpu.cfs_quota_us').write_text('-1')
    assert space.cpu_quota(str(tmp_path / 'none'), str(v1)) is None


@pytest.mark.parametrize('env, want', [({}, ('0.0.0.0', 7860)), ({'PORT': '7868'}, ('0.0.0.0', 7868)),
                                       ({'GRADIO_SERVER_PORT': '7861', 'GRADIO_SERVER_NAME': '127.0.0.1'},
                                        ('127.0.0.1', 7861))])
def test_main_launches_locked_ui_with_the_app_look(space, monkeypatch, env, want):
    for k in ('PORT', 'GRADIO_SERVER_PORT', 'GRADIO_SERVER_NAME', 'OMP_NUM_THREADS'):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    got = {}

    class Fake:
        def launch(self, **kw):
            got.update(kw)
    monkeypatch.setattr(space, 'build_ui', lambda: Fake())
    monkeypatch.setattr(space, 'lock_for_public', lambda demo: demo)
    monkeypatch.setattr(space.model_cache, 'preload_models', lambda *a, **k: None)
    monkeypatch.setattr(space, 'cpu_quota', lambda *a, **k: None)
    space.main()
    assert (got['server_name'], got['server_port']) == want
    assert got['inbrowser'] is False and got['share'] is False and got['footer_links'] == []
    assert got['theme'] is layout.THEME and got['css'] == layout.CSS and got['js'] == layout.JS
    assert got['head'] == layout.HEAD


def test_build_space_folder(tmp_path):
    """The build copies the app and only what it needs, and writes the Space README, requirements and packages."""
    build = _load('build_space')
    out = os.path.join(build.DIST, f'_test_{uuid.uuid4().hex[:8]}')
    try:
        try:
            written = build.build(out)
        except FileNotFoundError as e:                 # a checkout without the weights or examples
            pytest.skip(str(e))
        for must in ('app.py', 'README.md', 'requirements.txt', 'packages.txt', 'configs/demo.yaml',
                     'rsa/gui/layout.py', 'rsa/gui/static/app.js', 'runs/lane_cnn_s0/best.pt',
                     'runs/object_cnn_noaug_s0/bias.json', 'runs/object_cnn_noaug_s0/temperature.json',
                     'runs/thermal_finetune_s1/best.pt', 'runs/thermal_finetune_s1/meta.json',
                     'runs/E13/metrics.json', 'samples/boxes.csv', 'annotations/ref_signs/SOURCES.csv',
                     'annotations/sign_scenes/SOURCES.csv'):
            assert must.replace('/', os.sep) in written, must
        assert not [w for w in written if w.startswith(('tests', 'tools', 'docs', 'splits', '.git'))
                    or '__pycache__' in w or w.endswith('.pyc')]
        with open(os.path.join(out, 'app.py')) as f, open(os.path.join(ROOT, 'tools', 'deploy', 'space_app.py')) as g:
            assert f.read() == g.read()
        readme = open(os.path.join(out, 'README.md'), encoding='utf-8').read()
        head = readme.split('---')[1]
        assert 'sdk: gradio' in head and 'app_file: app.py' in head and 'python_version: "3.11"' in head
        assert f'sdk_version: "{gr.__version__}"' in head
        short = [ln for ln in head.splitlines() if ln.startswith('short_description:')][0]
        assert len(short.split(':', 1)[1].strip()) <= 60
        assert 'github.com' not in readme.lower() and 'licen' not in readme.lower()
        req = open(os.path.join(out, 'requirements.txt')).read().splitlines()
        assert req[0] == '--extra-index-url https://download.pytorch.org/whl/cpu'
        assert req[1].startswith('torch==') and req[1].endswith('+cpu') and req[2].startswith('torchvision==')
        assert not any(r.startswith('gradio') for r in req) and any(r.startswith('numpy==1.') for r in req)
        with pytest.raises(SystemExit):              # never deletes outside dist/
            build.build(str(tmp_path / 'elsewhere'))
    finally:
        shutil.rmtree(out, ignore_errors=True)
