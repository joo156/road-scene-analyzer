"""Tests for the free live demo kit (tools/deploy/kaggle_live): link validation (Python, kernel and landing page),
the ntfy announcement rules, the topic config, the kernel / dataset metadata, the dry-run commands of live.py, the
bundle round trip (zip -> kernel unpack) and the kernel's serve loop. Nothing here touches the network."""
import importlib.util
import json
import os
import re
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KIT = os.path.join(ROOT, 'tools', 'deploy', 'kaggle_live')

GOOD = ['https://abc123def456.gradio.live', 'https://abc123def456.gradio.live/', 'https://a-b-c.gradio.live']
BAD = ['javascript:alert(1)', 'http://abc.gradio.live', 'https://abc.gradio.live/admin', 'https://abc.gradio.live?x=1',
       'https://abc.gradio.live.evil.com', 'https://evil.com/abc.gradio.live', 'https://evil.com/?u=https://a.gradio.live',
       'https://ABC.gradio.live', 'https://a.b.gradio.live', 'https://.gradio.live', 'https://abc.gradio.live\n<script>',
       'data:text/html,hi', '', None, 42, 'offline']


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope='module')
def live():
    return _load('rsa_kaggle_live', os.path.join(KIT, 'live.py'))


@pytest.fixture(scope='module')
def kern():
    return _load('rsa_kaggle_live_kernel', os.path.join(KIT, 'live_kernel.py'))


# ---------------------------------------------------------------- link validation

@pytest.mark.parametrize('url', GOOD)
def test_valid_gradio_links_are_accepted(live, kern, url):
    assert live.valid_link(url) and kern.valid_link(url)


@pytest.mark.parametrize('url', BAD)
def test_other_urls_and_javascript_are_rejected(live, kern, url):
    assert not live.valid_link(url) and not kern.valid_link(url)


def test_landing_page_uses_the_same_link_rule():
    page = open(os.path.join(KIT, 'landing', 'index.html'), encoding='utf-8').read()
    js = re.search(r'const LINK_RE = /(.+?)/;', page).group(1)
    live = _load('rsa_kaggle_live2', os.path.join(KIT, 'live.py'))
    assert js.replace('\\/', '/') == live.LINK_RE.pattern
    assert page.count('__NTFY_TOPIC__') == 1
    # external data only reaches the page through textContent / href (never innerHTML), and the button opens safely
    assert 'innerHTML' not in page and 'rel="noopener' in page and 'target="_blank"' in page
    assert 'window.self !== window.top' in page                      # no auto-redirect inside the huggingface frame
    assert not re.search(r'<(link|script|img)[^>]+(src|href)="https?://', page)   # no external resources


def _msg(body, t, tags=None, event='message'):
    return {'event': event, 'time': t, 'message': body, 'tags': tags or []}


def test_latest_link_rules(live):
    now = 1_800_000_000
    a, b = 'https://aaa111.gradio.live', 'https://bbb222.gradio.live'
    msgs = [_msg(a, now - 9000), _msg(a, now - 7800), _msg(b, now - 3000, ['rsa-live', f'end-{now + 3600}']),
            _msg(b, now - 600, ['rsa-live', f'end-{now + 3600}']), _msg('javascript:alert(1)', now - 60),
            _msg('https://evil.example', now - 30)]
    info = live.latest_link(msgs, now)
    assert info['link'] == b and info['start'] == now - 3000 and info['end'] == now + 3600
    assert info['age'] == 600                                       # junk posted later is ignored
    assert live.latest_link(msgs + [_msg('offline', now - 10)], now) is None
    assert live.latest_link([_msg(b, now - live.FRESH_S - 1)], now) is None          # run went silent
    assert live.latest_link([_msg(b, now - 60, [f'end-{now - 1}'])], now) is None    # past its end
    assert live.latest_link([_msg(b, now - 60)], now)['end'] == now - 60 + live.RUN_S
    assert live.latest_link([], now) is None


def test_parse_ntfy_keeps_only_message_events(live):
    text = '\n'.join([json.dumps({'event': 'open', 'time': 1}), 'not json',
                      json.dumps(_msg('https://x1.gradio.live', 5)), json.dumps({'event': 'message', 'time': 6}),
                      json.dumps(_msg('offline', 7, event='keepalive'))])
    out = live.parse_ntfy(text)
    assert [m['message'] for m in out] == ['https://x1.gradio.live']


def test_link_from_log_line(live):
    assert live.link_from_log_line('  LIVE LINK: https://q1w2e3.gradio.live\n') == 'https://q1w2e3.gradio.live'
    assert live.link_from_log_line('[ 3.0 min] heartbeat: up 0h03m | LIVE LINK: https://q1w2e3.gradio.live') == \
        'https://q1w2e3.gradio.live'
    assert live.link_from_log_line('LIVE LINK: https://evil.com') is None
    assert live.link_from_log_line('LIVE LINK: (local only)') is None


# ---------------------------------------------------------------- config, metadata, landing

def test_config_is_created_once_with_a_random_topic(live, tmp_path):
    p = str(tmp_path / 'live_config.json')
    cfg = live.load_config(p)
    assert re.fullmatch(r'rsa-live-[a-z0-9]{24}', cfg['ntfy_topic']) and cfg['space_id'] == live.DEFAULT_SPACE
    assert live.load_config(p) == cfg                                # stable: not regenerated
    assert live.new_topic() != live.new_topic()
    json.dump({'ntfy_topic': 'bad topic/../x', 'space_id': 'a/b'}, open(p, 'w'))
    with pytest.raises(SystemExit):
        live.load_config(p)
    json.dump({'space_id': 'a/b'}, open(p, 'w'))
    with pytest.raises(SystemExit):
        live.load_config(p, create=False)


def test_repo_config_is_valid(live):
    cfg = json.load(open(os.path.join(KIT, 'live_config.json')))
    assert live.valid_topic(cfg['ntfy_topic']) and len(cfg['ntfy_topic']) >= 30
    assert cfg['space_id'] == 'YousefAlaa12/road-scene-analyzer'


def test_kernel_metadata_template(live):
    raw = json.load(open(os.path.join(KIT, 'kernel-metadata.json')))
    assert raw['id'] == 'USERNAME/rsa-live-demo' and raw['dataset_sources'] == ['USERNAME/rsa-live-app']
    meta = live.kernel_metadata('alice')
    assert meta['id'] == 'alice/rsa-live-demo' and meta['dataset_sources'] == ['alice/rsa-live-app']
    assert meta['kernel_type'] == 'script' and meta['language'] == 'python' and meta['is_private'] is True
    assert meta['enable_gpu'] is False and meta['enable_internet'] is True
    assert os.path.exists(os.path.join(KIT, meta['code_file']))
    assert live.dataset_metadata('alice')['id'] == 'alice/rsa-live-app'


def test_landing_dir_and_urls(live, tmp_path):
    out = live.landing_dir({'ntfy_topic': 'rsa-live-abc', 'space_id': 'Owner_X/my.space'}, out=str(tmp_path / 'l'))
    page = open(os.path.join(out, 'index.html'), encoding='utf-8').read()
    assert "const TOPIC = 'rsa-live-abc';" in page and '__NTFY_TOPIC__' not in page
    readme = open(os.path.join(out, 'README.md'), encoding='utf-8').read()
    header = readme.split('---')[1]
    assert 'sdk: static' in header and 'title: Road Scene Analyzer' in header and 'colorFrom: blue' in header
    short = re.search(r'short_description: (.+)', header).group(1)
    assert len(short) <= 60 and 'licen' not in readme.lower()
    assert live.landing_urls('YousefAlaa12/road-scene-analyzer') == (
        'https://huggingface.co/spaces/YousefAlaa12/road-scene-analyzer',
        'https://yousefalaa12-road-scene-analyzer.static.hf.space')
    assert live.landing_urls('Owner_X/my.space')[1] == 'https://owner-x-my-space.static.hf.space'


# ---------------------------------------------------------------- dry run

def test_dry_run_all_prints_every_command_and_changes_nothing(live, tmp_path, capsys):
    cfg = str(tmp_path / 'missing_config.json')
    live.main(['all', '--dry-run', '--user', 'alice', '--config', cfg, '--kaggle', 'kaggle', '--hf-python', 'hfpy'])
    out = capsys.readouterr().out
    folder = os.path.join(live.DIST, live.DATASET_SLUG)
    assert f'$ kaggle datasets create -p {folder} -q -t' in out
    assert '$ kaggle kernels status alice/rsa-live-demo' in out
    assert f'$ kaggle kernels push -p {os.path.join(live.DIST, "kernel")}' in out
    assert '$ hfpy -c <create_repo(space, static, public) + upload_folder>' in out
    assert 'https://huggingface.co/spaces/YousefAlaa12/road-scene-analyzer' in out
    assert '$ kaggle kernels logs alice/rsa-live-demo -f' in out
    assert '--accelerator' not in out and 'token' not in out.lower()
    assert not os.path.exists(cfg)                                   # a dry run writes no config


@pytest.mark.parametrize('step,want', [('status', '$ kaggle kernels status bob/rsa-live-demo'),
                                       ('start', '$ kaggle kernels push -p'),
                                       ('link', '$ kaggle kernels logs bob/rsa-live-demo -f')])
def test_dry_run_single_steps(live, capsys, step, want):
    live.main([step, '--dry-run', '--user', 'bob', '--kaggle', 'kaggle'])
    out = capsys.readouterr().out
    assert want in out and 'datasets create' not in out


# ---------------------------------------------------------------- bundle round trip and kernel pieces

def _fake_space(tmp_path):
    d = tmp_path / 'hf-space'
    (d / 'rsa' / 'gui').mkdir(parents=True)
    (d / 'app.py').write_text('print("app")\n')
    (d / 'rsa' / '__init__.py').write_text('')
    (d / 'rsa' / 'gui' / 'layout.py').write_text('')
    (d / 'rsa' / '__pycache__').mkdir()
    (d / 'rsa' / '__pycache__' / 'x.pyc').write_bytes(b'0')
    return str(d)


def test_bundle_round_trip_zip_and_unpacked(live, kern, tmp_path):
    cfg = {'ntfy_topic': 'rsa-live-roundtrip', 'space_id': 'a/b'}
    out = live.make_dataset_dir('alice', cfg, space_dir=_fake_space(tmp_path), out=str(tmp_path / 'ds'))
    with zipfile.ZipFile(os.path.join(out, live.APP_ZIP)) as z:
        names = set(z.namelist())
    assert {'rsa_live_app/app.py', 'rsa_live_app/rsa/gui/layout.py', 'rsa_live_app/live_config.json'} <= names
    assert not any('__pycache__' in n for n in names)
    assert json.load(open(os.path.join(out, 'dataset-metadata.json')))['id'] == 'alice/rsa-live-app'
    # as uploaded (zip) ...
    inp = tmp_path / 'input'
    (inp / 'datasets' / 'alice' / 'rsa-live-app').mkdir(parents=True)
    os.replace(os.path.join(out, live.APP_ZIP), inp / 'datasets' / 'alice' / 'rsa-live-app' / live.APP_ZIP)
    src = kern.find_bundle(None, str(inp))
    app = kern.unpack(src, str(tmp_path / 'work' / 'app'))
    assert kern.is_app_dir(app) and kern.load_config(os.path.join(app, 'live_config.json'))['ntfy_topic'] == \
        'rsa-live-roundtrip'
    # ... and as Kaggle shows it (unpacked into <zip name>/<top folder>/), which wins over a zip
    unpacked = inp / 'datasets' / 'alice' / 'rsa-live-app' / 'rsa_live_app' / 'rsa_live_app'
    os.makedirs(unpacked.parent)
    os.replace(app, unpacked)
    assert kern.find_bundle(None, str(inp)) == str(unpacked)
    with pytest.raises(SystemExit):
        kern.find_bundle(None, str(tmp_path / 'empty'))


def test_unpack_refuses_unsafe_zip(kern, tmp_path):
    zp = str(tmp_path / 'evil.zip')
    with zipfile.ZipFile(zp, 'w') as z:
        z.writestr('../escape.py', 'x')
    with pytest.raises(SystemExit):
        kern.unpack(zp, str(tmp_path / 'app'))


def test_kernel_args_pip_and_constraints(kern):
    args = kern.parse_args(['--local', '--port', '7869', '-f', '/tmp/kernel.json'])   # notebook launcher args ignored
    assert args.local and args.port == 7869 and args.hours == 11.75
    cmd = kern.pip_command('gradio==6.32.0', '/w/c.txt')
    assert cmd[1:4] == ['-m', 'pip', 'install'] and 'gradio==6.32.0' in cmd and cmd[-2:] == ['-c', '/w/c.txt']
    assert kern.pip_command('g', 'c', break_system=True)[-1] == '--break-system-packages'
    assert all(re.fullmatch(r'(torch|torchvision|numpy)==\S+', line) for line in kern.constraints_text().split())


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_relay_posts_only_gradio_links_and_never_raises(kern):
    sent = []

    def ok(req, timeout=None):
        sent.append(req)
        return _Resp()

    r = kern.Relay('rsa-live-test', opener=ok)
    assert r.post('https://z9.gradio.live', end_ts=1_800_000_000)
    req = sent[-1]
    assert req.full_url == 'https://ntfy.sh/rsa-live-test' and req.data == b'https://z9.gradio.live'
    assert req.get_header('Title') == kern.NTFY_TITLE and req.get_header('Tags') == 'rsa-live,end-1800000000'
    assert not r.post('https://evil.com') and len(sent) == 1
    assert r.post(kern.OFFLINE)

    def boom(req, timeout=None):
        raise OSError('network down')

    assert kern.Relay('rsa-live-test', opener=boom).post('https://z9.gradio.live', tries=1) is False
    assert kern.Relay(None, opener=ok).post('https://z9.gradio.live') is False
    assert kern.Relay('bad topic/..', opener=ok).topic is None


def test_serve_recovers_a_dead_link_and_refreshes_the_relay(kern, monkeypatch, tmp_path):
    clock = {'t': 0.0}
    monkeypatch.setattr(kern, 'T0', 0.0)
    monkeypatch.setattr(kern, 'url_ok', lambda url, timeout=20: url != 'https://old1.gradio.live')
    monkeypatch.setattr(kern, 'new_tunnel', lambda demo: 'https://new2.gradio.live')
    posts = []

    class FakeRelay:
        def post(self, body, end_ts=None, tries=4):
            posts.append(body)
            return True

    args = kern.parse_args(['--work', str(tmp_path), '--check-s', '60', '--heartbeat-min', '5', '--relay-min', '20'])

    def sleep(s):
        clock['t'] += s

    link = kern.serve(None, args, FakeRelay(), 'https://old1.gradio.live', end_ts=3600, sleep=sleep,
                      clock=lambda: clock['t'])
    assert link == 'https://new2.gradio.live'
    assert posts[0] == 'https://new2.gradio.live' and len(posts) >= 2        # new link at once, then refreshed
    assert open(tmp_path / kern.LINK_FILE).read().startswith('https://new2.gradio.live\n')
    assert clock['t'] >= 3600
