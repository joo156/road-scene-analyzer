"""Free live demo of the Road Scene Analyzer: a Kaggle CPU kernel serves the app behind a public Gradio share link,
and a static Hugging Face Space (the landing page) always forwards to the current link.

  live.py all        upload + start, publish the landing page if it does not exist yet, then wait for the link
  live.py upload     build dist/hf-space (tools/deploy/build_space.py), zip it with live_config.json into
                     dist/kaggle-live/rsa-live-app/ and create the PRIVATE dataset <user>/rsa-live-app, or a new
                     version of it; wait until Kaggle says ready
  live.py start      push the kernel <user>/rsa-live-demo (private, CPU, internet on): this starts a new run.
                     Refuses while a run is already going (--force starts another one anyway)
  live.py status     the kernel's status
  live.py link       the CURRENT share link (latest ntfy announcement, validated) with its age, the permanent
                     landing page and the Kaggle notebook page. --wait N keeps looking for N seconds
  live.py landing    (re)publish the landing page Space (static, free) with the hf CLI venv

How the link travels: live_kernel.py posts it to https://ntfy.sh/<ntfy_topic> (live_config.json; a long random
name, no account); the landing page and `link` read the latest message and accept only
https://<name>.gradio.live. Fallback: the kernel also prints it in its log ("LIVE LINK: ..."), which
`kaggle kernels logs <user>/rsa-live-demo -f` streams while the run is going (used by `link --from-log`).

The Kaggle username comes from --user or `kaggle config view`; the token files are never opened or printed by
this script (the kaggle and hf CLIs read them themselves). --dry-run prints the commands and changes nothing.
Usage: .venv/bin/python tools/deploy/kaggle_live/live.py all [--user NAME] [--dry-run]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import re
import secrets
import shutil
import string
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DIST = os.path.join(ROOT, 'dist', 'kaggle-live')
SPACE_DIR = os.path.join(ROOT, 'dist', 'hf-space')
BUILD_SPACE = os.path.join(ROOT, 'tools', 'deploy', 'build_space.py')
KERNEL_FILE = os.path.join(HERE, 'live_kernel.py')
KERNEL_TEMPLATE = os.path.join(HERE, 'kernel-metadata.json')
LANDING_SRC = os.path.join(HERE, 'landing')
CONFIG_PATH = os.path.join(HERE, 'live_config.json')
DATASET_SLUG = 'rsa-live-app'
KERNEL_SLUG = 'rsa-live-demo'
APP_ZIP = 'rsa_live_app.zip'
ZIP_TOP = 'rsa_live_app'
CONFIG_NAME = 'live_config.json'
DEFAULT_SPACE = 'YousefAlaa12/road-scene-analyzer'
TOPIC_PLACEHOLDER = '__NTFY_TOPIC__'
NTFY = 'https://ntfy.sh'
LINK_RE = re.compile(r'^https://[a-z0-9-]+\.gradio\.live/?$')
TOPIC_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
LOG_LINK_RE = re.compile(r'LIVE LINK:\s*(https://[a-z0-9-]+\.gradio\.live/?)\s*$')
FRESH_S = 45 * 60        # the kernel re-posts every 20 min: an older announcement means the run ended
RUN_S = 12 * 3600        # Kaggle CPU session limit
OFFLINE = 'offline'


# ---------------------------------------------------------------- small helpers (unit tested)

def valid_link(url) -> bool:
    """Only https://<name>.gradio.live (optionally with a trailing slash) is ever shown or followed."""
    return isinstance(url, str) and bool(LINK_RE.match(url.strip()))


def valid_topic(topic) -> bool:
    return isinstance(topic, str) and bool(TOPIC_RE.match(topic))


def new_topic(n=24) -> str:
    alphabet = string.ascii_lowercase + string.digits
    return 'rsa-live-' + ''.join(secrets.choice(alphabet) for _ in range(n))


def load_config(path=CONFIG_PATH, create=True) -> dict:
    """live_config.json -> {'ntfy_topic', 'space_id'}; written once with a fresh random topic when missing."""
    cfg = {}
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
    changed = False
    if not cfg.get('ntfy_topic'):
        if not create:
            raise SystemExit(f'{path} has no ntfy_topic')
        cfg['ntfy_topic'] = new_topic()
        changed = True
    if not cfg.get('space_id'):
        cfg['space_id'] = DEFAULT_SPACE
        changed = True
    if not valid_topic(cfg['ntfy_topic']):
        raise SystemExit(f'{path}: ntfy_topic must be 1-64 letters, digits, - or _')
    if not re.match(r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$', cfg['space_id']):
        raise SystemExit(f'{path}: space_id must look like owner/name')
    if changed:
        with open(path, 'w') as f:
            f.write(json.dumps(cfg, indent=2) + '\n')
    return cfg


def landing_urls(space_id) -> tuple[str, str]:
    """(the huggingface.co Space page, the direct static page) of a Space id."""
    owner, name = space_id.split('/', 1)
    sub = re.sub(r'[^a-z0-9-]', '-', f'{owner}-{name}'.lower())
    return f'https://huggingface.co/spaces/{space_id}', f'https://{sub}.static.hf.space'


def notebook_url(user) -> str:
    return f'https://www.kaggle.com/code/{user}/{KERNEL_SLUG}'


def dataset_metadata(user) -> dict:
    return {'title': 'rsa live app', 'id': f'{user}/{DATASET_SLUG}', 'licenses': [{'name': 'other'}],
            'subtitle': 'Road Scene Analyzer app for the live demo kernel (private, course project)'}


def kernel_metadata(user, template=KERNEL_TEMPLATE) -> dict:
    with open(template) as f:
        meta = json.load(f)
    meta['id'] = f'{user}/{KERNEL_SLUG}'
    meta['dataset_sources'] = [f'{user}/{DATASET_SLUG}']
    return meta


def parse_ntfy(text) -> list[dict]:
    """ntfy's newline-delimited JSON -> message events (other events and broken lines are skipped)."""
    out = []
    for line in (text or '').splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if isinstance(m, dict) and m.get('event') == 'message' and isinstance(m.get('message'), str) \
                and isinstance(m.get('time'), (int, float)):
            out.append(m)
    return out


def latest_link(messages, now=None) -> dict | None:
    """The live run's {'link', 'start', 'end', 'age'} from ntfy messages, or None. Same rules as the landing page:
    only valid gradio.live links and 'offline' count (anything else anyone posts is ignored); the newest one wins;
    it must be younger than FRESH_S and before the run's end (tag end-<unix>, else start + 12 h)."""
    now = time.time() if now is None else now
    msgs = sorted(({'body': m['message'].strip(), 'time': m['time'], 'tags': m.get('tags') or []}
                   for m in messages if m['message'].strip() == OFFLINE or valid_link(m['message'])),
                  key=lambda m: m['time'])
    if not msgs or msgs[-1]['body'] == OFFLINE or now - msgs[-1]['time'] > FRESH_S:
        return None
    last = msgs[-1]
    start = last['time']
    for m in reversed(msgs):
        if m['body'] != last['body']:
            break
        start = m['time']
    end = start + RUN_S
    for t in last['tags']:
        g = re.match(r'^end-(\d{9,11})$', str(t))
        if g:
            end = int(g.group(1))
    if now > end:
        return None
    return {'link': last['body'], 'start': start, 'end': end, 'age': now - last['time']}


def link_from_log_line(line) -> str | None:
    m = LOG_LINK_RE.search(line or '')
    return m.group(1) if m else None


def hm(seconds) -> str:
    seconds = max(0, int(seconds))
    return f'{seconds // 3600} h {seconds % 3600 // 60:02d} min'


# ---------------------------------------------------------------- kaggle CLI

def default_kaggle():
    for p in (shutil.which('kaggle'), os.path.expanduser('~/.venvs/kaggle-cli/bin/kaggle')):
        if p and os.path.exists(p):
            return p
    return 'kaggle'


def default_hf_python():
    p = os.path.expanduser('~/.venvs/hf-cli/bin/python')
    return p if os.path.exists(p) else sys.executable


def cli(args, cmd, check=True, capture=False):
    """Run `kaggle <cmd>`; in --dry-run only print it. Returns CompletedProcess (None in a dry run)."""
    full = [args.kaggle] + cmd
    print('$ ' + ' '.join(full), flush=True)
    if args.dry_run:
        return None
    r = subprocess.run(full, text=True, capture_output=capture)
    if capture and r.stdout:
        print(r.stdout.strip())
    if check and r.returncode != 0:
        raise SystemExit(f'kaggle {" ".join(cmd[:2])} failed (exit {r.returncode}): {(r.stderr or "").strip()[:500]}')
    return r


def username(args):
    """--user, else the 'username:' line of `kaggle config view` (only that line is read)."""
    if args.user:
        return args.user
    if args.dry_run:
        return 'USERNAME'
    r = subprocess.run([args.kaggle, 'config', 'view'], text=True, capture_output=True)
    m = re.search(r'username:\s*(\S+)', r.stdout or '')
    if not m or m.group(1) in ('None', ''):
        raise SystemExit('could not read the username from `kaggle config view`; pass --user YOUR_KAGGLE_NAME')
    return m.group(1)


def kernel_status(args, user) -> str:
    """'running', 'complete', 'error', 'cancel...', 'queued', ... ('' when unknown)."""
    r = cli(args, ['kernels', 'status', f'{user}/{KERNEL_SLUG}'], check=False, capture=True)
    if r is None:
        return ''
    text = ((r.stdout or '') + (r.stderr or '')).lower()
    m = re.search(r'kernelworkerstatus\.([a-z_]+)', text) or re.search(r'has status "([a-z_]+)"', text)
    return m.group(1) if m else text.strip()[:200]


# ---------------------------------------------------------------- upload

def build_space(args):
    """dist/hf-space from the current project (tools/deploy/build_space.py, unchanged)."""
    if args.no_build:
        if not os.path.isfile(os.path.join(SPACE_DIR, 'app.py')):
            raise SystemExit(f'{SPACE_DIR} does not exist: run without --no-build')
        return SPACE_DIR
    print(f'building {os.path.relpath(SPACE_DIR, ROOT)} with tools/deploy/build_space.py', flush=True)
    if args.dry_run:
        return SPACE_DIR
    spec = importlib.util.spec_from_file_location('rsa_build_space', BUILD_SPACE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = mod.build(SPACE_DIR)
    print(f'  {len(files)} files', flush=True)
    return SPACE_DIR


def make_dataset_dir(user, cfg, space_dir=SPACE_DIR, out=None):
    """<out>/rsa_live_app.zip (the app under rsa_live_app/, plus live_config.json), live_config.json and
    dataset-metadata.json. Returns out."""
    out = out or os.path.join(DIST, DATASET_SLUG)
    os.makedirs(out, exist_ok=True)
    cfg_text = json.dumps({'ntfy_topic': cfg['ntfy_topic'], 'space_id': cfg['space_id']}, indent=2) + '\n'
    tmp = os.path.join(out, APP_ZIP + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for d, dirs, names in os.walk(space_dir):
            dirs[:] = sorted(x for x in dirs if x != '__pycache__')
            for n in sorted(names):
                if n.endswith('.pyc') or n == '.DS_Store':
                    continue
                p = os.path.join(d, n)
                z.write(p, f'{ZIP_TOP}/{os.path.relpath(p, space_dir)}')
        z.writestr(f'{ZIP_TOP}/{CONFIG_NAME}', cfg_text)
    os.replace(tmp, os.path.join(out, APP_ZIP))
    with open(os.path.join(out, CONFIG_NAME), 'w') as f:
        f.write(cfg_text)
    with open(os.path.join(out, 'dataset-metadata.json'), 'w') as f:
        json.dump(dataset_metadata(user), f, indent=2)
    return out


def step_upload(args, user, cfg):
    build_space(args)
    folder = os.path.join(DIST, DATASET_SLUG)
    ds = f'{user}/{DATASET_SLUG}'
    if not args.dry_run:
        make_dataset_dir(user, cfg)
        print(f'{os.path.relpath(folder, ROOT)}/{APP_ZIP}: '
              f'{os.path.getsize(os.path.join(folder, APP_ZIP)) / 1e6:.1f} MB', flush=True)
    exists = (not args.dry_run) and subprocess.run([args.kaggle, 'datasets', 'status', ds],
                                                   text=True, capture_output=True).returncode == 0
    if exists:
        cli(args, ['datasets', 'version', '-p', folder, '-m', f'app {time.strftime("%Y-%m-%d %H:%M")}', '-q', '-t'])
    else:
        cli(args, ['datasets', 'create', '-p', folder, '-q', '-t'])          # private unless --public is given
    if args.dry_run:
        return
    for _ in range(90):
        r = subprocess.run([args.kaggle, 'datasets', 'status', ds], text=True, capture_output=True)
        out = (r.stdout or '').strip().lower()
        print(f'dataset {ds}: {out or (r.stderr or "").strip()[:200]}', flush=True)
        if 'ready' in out:
            return
        time.sleep(10)
    raise SystemExit(f'dataset {ds} is not ready after 15 minutes; check it on kaggle.com, then run `live.py start`')


# ---------------------------------------------------------------- start

def kernel_dir(user, out=None):
    """<out>/ with live_kernel.py and kernel-metadata.json filled in for this user."""
    d = out or os.path.join(DIST, 'kernel')
    os.makedirs(d, exist_ok=True)
    shutil.copy(KERNEL_FILE, os.path.join(d, 'live_kernel.py'))
    meta = kernel_metadata(user)
    with open(os.path.join(d, 'kernel-metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    return d, meta


def step_start(args, user):
    status = kernel_status(args, user)
    if status in ('running', 'queued') and not args.force:
        print(f'{user}/{KERNEL_SLUG} is already {status}: not starting another run (its link: `live.py link`).\n'
              f'Stop it on {notebook_url(user)} first, or pass --force to start a second run anyway.')
        return False
    if args.dry_run:
        d, meta = os.path.join(DIST, 'kernel'), kernel_metadata(user)
    else:
        d, meta = kernel_dir(user, out=os.path.join(DIST, 'kernel'))
    cli(args, ['kernels', 'push', '-p', d])
    print(f'started a new run of {meta["id"]} (CPU, internet on, private notebook): {notebook_url(user)}')
    return True


# ---------------------------------------------------------------- link

def fetch_ntfy(topic, since='12h', opener=urllib.request.urlopen, timeout=20) -> list[dict]:
    url = f'{NTFY}/{urllib.parse.quote(topic)}/json?poll=1&since={since}'
    req = urllib.request.Request(url, headers={'User-Agent': 'rsa-live-launcher'})
    with opener(req, timeout=timeout) as r:
        return parse_ntfy(r.read().decode('utf-8', 'replace'))


def link_from_log(args, user, timeout=90) -> str | None:
    """Fallback: stream the running kernel's log (`kaggle kernels logs -f`, replayed from the start) and return the
    last 'LIVE LINK:' line seen once the replay goes quiet, or None after timeout."""
    cmd = [args.kaggle, 'kernels', 'logs', f'{user}/{KERNEL_SLUG}', '-f']
    print('$ ' + ' '.join(cmd), flush=True)
    if args.dry_run:
        return None
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    q = queue.Queue()
    threading.Thread(target=lambda: [q.put(line) for line in p.stdout] + [q.put(None)], daemon=True).start()
    found, t0 = None, time.time()
    try:
        while time.time() - t0 < timeout:
            try:
                line = q.get(timeout=8 if found else max(1, timeout - (time.time() - t0)))
            except queue.Empty:
                if found:
                    break                     # replay finished; the last link printed is the current one
                continue
            if line is None:
                break
            found = link_from_log_line(line) or found
    finally:
        p.kill()
    return found


def print_link(info, cfg, user):
    page, direct = landing_urls(cfg['space_id'])
    print('\n' + '=' * 72)
    print(f'  LIVE LINK: {info["link"]}')
    print('=' * 72)
    print(f'  announced {hm(info["age"])} ago; this run started '
          f'{time.strftime("%a %H:%M", time.localtime(info["start"]))} and stops at about '
          f'{time.strftime("%a %H:%M", time.localtime(info["end"]))} (local time)')
    print(f'  permanent page (always forwards to the current link): {page}')
    print(f'  direct page: {direct}')
    print(f'  Kaggle notebook: {notebook_url(user)}\n', flush=True)


def step_link(args, user, cfg, wait=0, after=None):
    """Print the current link (ntfy, else the kernel log). wait: keep looking this many seconds; after: only accept
    a run whose link was first announced after this time (a just-started run, not the one before it)."""
    page, _ = landing_urls(cfg['space_id'])
    url = f'{NTFY}/<ntfy_topic from live_config.json>/json?poll=1&since=12h'
    if args.dry_run:
        print(f'read {url}')
        link_from_log(args, user)
        return None
    t0, last_status = time.time(), 0
    while True:
        try:
            info = latest_link(fetch_ntfy(cfg['ntfy_topic']))
        except Exception as e:
            print(f'ntfy not reachable ({type(e).__name__}: {e})')
            info = None
        if info and after and info['start'] < after:
            info = None                        # still the previous run's announcement
        if info:
            print_link(info, cfg, user)
            return info['link']
        if time.time() - t0 >= wait:
            break
        if time.time() - last_status > 60:
            last_status = time.time()
            status = kernel_status(args, user)
            print(f'[{(time.time() - t0) / 60:4.1f} min] kernel: {status or "?"}; no live link announced yet', flush=True)
            if status in ('error', 'complete', 'cancel_requested', 'cancel_acknowledged'):
                print(f'the run is {status}. Its log: `kaggle kernels logs {user}/{KERNEL_SLUG}` or {notebook_url(user)}')
                return None
        time.sleep(15)
    status = kernel_status(args, user)
    if status == 'running':
        print('no announcement on ntfy; reading the kernel log instead (can take a minute)...', flush=True)
        link = link_from_log(args, user)
        if valid_link(link):
            print(f'\n  LIVE LINK (from the Kaggle log): {link}\n  permanent page: {page}\n')
            return link
    print(f'No live link right now (kernel status: {status or "unknown"}).\n'
          f'  Start a run: .venv/bin/python tools/deploy/kaggle_live/live.py start\n'
          f'  Notebook page (Log of the running version shows "LIVE LINK: ..."): {notebook_url(user)}\n'
          f'  Permanent page: {page}')
    return None


# ---------------------------------------------------------------- landing page

def landing_dir(cfg, out=None):
    """<out>/index.html (the topic filled in) and README.md (the Space header) for the static Space."""
    out = out or os.path.join(DIST, 'landing')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(LANDING_SRC, 'index.html'), encoding='utf-8') as f:
        page = f.read()
    if page.count(TOPIC_PLACEHOLDER) != 1:
        raise SystemExit(f'landing/index.html must contain {TOPIC_PLACEHOLDER} exactly once')
    with open(os.path.join(out, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(page.replace(TOPIC_PLACEHOLDER, cfg['ntfy_topic']))
    shutil.copy(os.path.join(LANDING_SRC, 'README.md'), os.path.join(out, 'README.md'))
    return out


HF_PUBLISH = '''import sys
from huggingface_hub import HfApi
folder, space_id = sys.argv[1], sys.argv[2]
api = HfApi()
api.create_repo(space_id, repo_type="space", space_sdk="static", private=False, exist_ok=True)
api.upload_folder(folder_path=folder, repo_id=space_id, repo_type="space", commit_message="Update the landing page")
print("published", space_id)
'''


def space_exists(space_id, opener=urllib.request.urlopen) -> bool:
    try:
        with opener(urllib.request.Request(f'https://huggingface.co/api/spaces/{space_id}',
                                           headers={'User-Agent': 'rsa-live-launcher'}), timeout=20) as r:
            return r.status == 200
    except Exception:
        return False


def step_landing(args, cfg):
    page, direct = landing_urls(cfg['space_id'])
    folder = landing_dir(cfg) if not args.dry_run else os.path.join(DIST, 'landing')
    cmd = [args.hf_python, '-c', HF_PUBLISH, folder, cfg['space_id']]
    print(f'$ {args.hf_python} -c <create_repo(space, static, public) + upload_folder> {folder} {cfg["space_id"]}',
          flush=True)
    if not args.dry_run:
        r = subprocess.run(cmd, text=True, capture_output=True)
        if r.returncode != 0:
            raise SystemExit(f'publishing the landing page failed: {(r.stderr or r.stdout).strip()[-800:]}')
        print(r.stdout.strip())
    print(f'landing page: {page}\n  direct: {direct}', flush=True)


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description='Free live demo on Kaggle: upload, start, status, link, landing, all')
    ap.add_argument('step', choices=['all', 'upload', 'start', 'status', 'link', 'landing'])
    ap.add_argument('--user', help='Kaggle username (default: from `kaggle config view`)')
    ap.add_argument('--kaggle', default=default_kaggle(), help='kaggle CLI executable')
    ap.add_argument('--hf-python', default=default_hf_python(), help='python with huggingface_hub, logged in')
    ap.add_argument('--config', default=CONFIG_PATH, help='live_config.json (ntfy topic, landing Space id)')
    ap.add_argument('--dry-run', action='store_true', help='print the commands, run nothing remote')
    ap.add_argument('--force', action='store_true', help='start: push even while a run is going')
    ap.add_argument('--no-build', action='store_true', help='upload: reuse dist/hf-space as it is')
    ap.add_argument('--wait', type=int, default=None,
                    help='link: keep looking this many seconds (default 0; `all` waits 1200)')
    ap.add_argument('--no-wait', action='store_true', help='all: do not wait for the link')
    args = ap.parse_args(argv)
    if os.path.exists(args.config) or not args.dry_run:
        cfg = load_config(args.config, create=not args.dry_run)
    else:                                       # a dry run never writes the config
        cfg = {'ntfy_topic': 'TOPIC', 'space_id': DEFAULT_SPACE}
    user = username(args) if args.step != 'landing' else (args.user or 'USERNAME')
    started_at, started = None, False
    busy = args.step == 'all' and not args.force and kernel_status(args, user) in ('running', 'queued')
    if busy:
        print(f'{user}/{KERNEL_SLUG} is already running: nothing uploaded or started. Its link:')
    if args.step == 'upload' or (args.step == 'all' and not busy):
        step_upload(args, user, cfg)
    if args.step == 'start' or (args.step == 'all' and not busy):
        started_at = time.time() - 60
        started = step_start(args, user)
    if args.step == 'landing' or (args.step == 'all' and (args.dry_run or not space_exists(cfg['space_id']))):
        step_landing(args, cfg)
    if args.step == 'status':
        print(f'{user}/{KERNEL_SLUG}: {kernel_status(args, user) or "unknown"}  ({notebook_url(user)})')
    if args.step == 'link' or (args.step == 'all' and not args.no_wait):
        wait = args.wait if args.wait is not None else (1200 if args.step == 'all' and started else 0)
        step_link(args, user, cfg, wait=wait, after=started_at if started else None)


if __name__ == '__main__':
    main()
