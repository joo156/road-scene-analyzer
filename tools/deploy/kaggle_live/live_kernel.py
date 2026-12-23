"""Kaggle script kernel: the Road Scene Analyzer live demo behind a PUBLIC Gradio share link (free Kaggle CPU).

Inputs (kernel-metadata.json dataset_sources): <user>/rsa-live-app, the PRIVATE dataset that live.py uploads:
  rsa_live_app.zip   dist/hf-space/ from tools/deploy/build_space.py (app.py = tools/deploy/space_app.py, rsa/,
                     configs/, the examples, the three trained models). Kaggle unpacks zips on its side; both the
                     zip and the unpacked folder are found.
  live_config.json   {"ntfy_topic": ..., "space_id": ...}: where the link is announced for the landing page.
Steps (all logged):
  1. find the app under /kaggle/input/** and copy it to /kaggle/working/app
  2. print the image's versions; pip installs gradio==6.32.0 when the image lacks it, holding torch, torchvision
     and numpy at the image's versions (constraints file); ffmpeg from apt only when missing
  3. load the bundle's app.py (= space_app) and use its own functions: limit_threads, model_cache.preload_models,
     lock_for_public(build_ui()), the THEME / CSS / JS / HEAD of rsa.gui.layout and the launch options of
     space_app.main, plus share=True. No project file is changed.
  4. print the share link in a frame ("LIVE LINK: https://....gradio.live"), write it to
     /kaggle/working/LIVE_LINK.txt and post it to https://ntfy.sh/<topic> (read by the landing page and by
     `live.py link`); a background self-test analyses one Image example and one Thermal sample through the GUI
     handlers (stack check on the image's torch / numpy) and prints the result
  5. keep serving until --hours (default 11.75; Kaggle stops a CPU session at 12 h). Every minute the link is
     checked from outside; after 3 failures in a row a new tunnel is opened and announced. A heartbeat line
     (uptime, time left, the link) every --heartbeat-min minutes, the ntfy post again every --relay-min minutes.
     At the end: "offline" to ntfy, server closed, the app copy removed, exit 0.
Local test (no Kaggle, no share link, nothing posted):
  .venv/bin/python tools/deploy/kaggle_live/live_kernel.py --bundle dist/hf-space --work /tmp/x --local --port 7869
Only the standard library is imported before gradio is installed.
"""
import argparse
import glob
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import zipfile
from importlib import metadata

T0 = time.time()
GRADIO_VERSION = '6.32.0'
APP_ZIP = 'rsa_live_app.zip'
CONFIG_NAME = 'live_config.json'
LINK_FILE = 'LIVE_LINK.txt'
KAGGLE_INPUT = '/kaggle/input'
KAGGLE_WORK = '/kaggle/working'
KEEP_VERSIONS = ('torch', 'torchvision', 'numpy')   # never changed by the gradio install
LINK_RE = re.compile(r'^https://[a-z0-9-]+\.gradio\.live/?$')
TOPIC_RE = re.compile(r'^[A-Za-z0-9_-]{1,64}$')
NTFY = 'https://ntfy.sh'
NTFY_TITLE = 'Road Scene Analyzer live demo'
OFFLINE = 'offline'
FAILS_BEFORE_NEW_TUNNEL = 3


def say(msg):
    print(f'[{(time.time() - T0) / 60:6.1f} min] {msg}', flush=True)


def hms(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds // 3600}h{seconds % 3600 // 60:02d}m'


def banner(link, note=''):
    line = '=' * 78
    print(f'\n{line}\n{line}\n  LIVE LINK: {link}\n{("  " + note) if note else ""}\n{line}\n{line}\n', flush=True)


def valid_link(url):
    return isinstance(url, str) and bool(LINK_RE.match(url.strip()))


# ---------------------------------------------------------------- 1. bundle

def is_app_dir(d):
    return os.path.isfile(os.path.join(d, 'app.py')) and os.path.isfile(os.path.join(d, 'rsa', 'gui', 'layout.py'))


def find_bundle(explicit=None, root=KAGGLE_INPUT):
    """An app folder (app.py + rsa/gui/layout.py) or rsa_live_app.zip, searched under root (shortest path first)."""
    if explicit:
        if not os.path.exists(explicit):
            raise SystemExit(f'--bundle {explicit} does not exist')
        return os.path.abspath(explicit)
    dirs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(root, '**', 'app.py'), recursive=True)
                   if is_app_dir(os.path.dirname(p))}, key=len)
    if dirs:
        return dirs[0]
    zips = sorted(glob.glob(os.path.join(root, '**', APP_ZIP), recursive=True), key=len)
    if zips:
        return zips[0]
    raise SystemExit(f'app bundle not found under {root}: attach the <user>/rsa-live-app dataset (live.py upload)')


def _safe_names(z):
    for n in z.namelist():
        if n.startswith('/') or '..' in n.replace('\\', '/').split('/'):
            raise SystemExit(f'unsafe path in the bundle zip: {n}')
    return z.namelist()


def unpack(src, dest):
    """Copy the bundle (folder or zip) to dest, fresh. Returns dest (an app folder)."""
    if os.path.exists(dest):
        shutil.rmtree(dest)
    if os.path.isdir(src):
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    else:
        tmp = dest + '_unzip'
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(src) as z:
            _safe_names(z)
            z.extractall(tmp)
        inner = [os.path.dirname(p) for p in glob.glob(os.path.join(tmp, '**', 'app.py'), recursive=True)
                 if is_app_dir(os.path.dirname(p))]
        if not inner:
            raise SystemExit(f'{src} holds no app.py next to rsa/gui/layout.py')
        shutil.move(sorted(inner, key=len)[0], dest)
        shutil.rmtree(tmp, ignore_errors=True)
    if not is_app_dir(dest):
        raise SystemExit(f'{src} is not an app bundle (no app.py next to rsa/gui/layout.py)')
    return dest


def load_config(explicit=None, root=KAGGLE_INPUT):
    """live_config.json (explicit path, else the first one under root) -> dict; {} when there is none."""
    path = explicit
    if not path:
        hits = sorted(glob.glob(os.path.join(root, '**', CONFIG_NAME), recursive=True), key=len)
        path = hits[0] if hits else None
    if not path or not os.path.isfile(path):
        return {}
    with open(path) as f:
        cfg = json.load(f)
    topic = cfg.get('ntfy_topic')
    if topic and not TOPIC_RE.match(topic):
        raise SystemExit(f'{path}: ntfy_topic must be 1-64 letters, digits, - or _')
    return cfg


# ---------------------------------------------------------------- 2. environment

def run_stream(cmd, timeout=None):
    """Run cmd, echo its output line by line (Kaggle's log only shows what this process prints). -> (rc, text)."""
    say('$ ' + ' '.join(cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = []
    t0 = time.time()
    for line in p.stdout:
        out.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
        if timeout and time.time() - t0 > timeout:
            p.kill()
            break
    p.wait()
    return p.returncode, ''.join(out)


def installed(dist):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return None


def print_versions():
    say('python ' + sys.version.split()[0] + ' | ' + ' | '.join(
        f'{d} {installed(d) or "-"}' for d in ('torch', 'torchvision', 'numpy', 'opencv-python',
                                               'opencv-python-headless', 'pandas', 'pillow', 'gradio')))
    say(f'ffmpeg: {shutil.which("ffmpeg") or "not found"} | cpus: {os.cpu_count()}')


def constraints_text(keep=KEEP_VERSIONS):
    return ''.join(f'{d}=={installed(d)}\n' for d in keep if installed(d))


def pip_command(spec, constraints_path, break_system=False):
    cmd = [sys.executable, '-m', 'pip', 'install', '-q', '--no-input', '--disable-pip-version-check',
           '--progress-bar', 'off', spec, '-c', constraints_path]
    return cmd + (['--break-system-packages'] if break_system else [])


def ensure_gradio(work, version=GRADIO_VERSION):
    have = installed('gradio')
    if have == version:
        say(f'gradio {have} already installed')
        return
    say(f'gradio {have or "not installed"}: installing gradio=={version} (torch / torchvision / numpy held)')
    cpath = os.path.join(work, 'pip_constraints.txt')
    with open(cpath, 'w') as f:
        f.write(constraints_text())
    rc, out = run_stream(pip_command(f'gradio=={version}', cpath))
    if rc != 0 and 'externally-managed' in out:
        rc, out = run_stream(pip_command(f'gradio=={version}', cpath, break_system=True))
    if rc != 0:
        raise SystemExit(f'pip install gradio=={version} failed (exit {rc}); see the log above')
    importlib.invalidate_caches()
    say(f'gradio {installed("gradio")} installed')


def ensure_ffmpeg():
    """Gradio converts the annotated mp4 to H.264 with ffmpeg when OpenCV cannot write H.264 itself."""
    if shutil.which('ffmpeg'):
        return True
    if shutil.which('apt-get') and hasattr(os, 'geteuid') and os.geteuid() == 0:
        run_stream(['apt-get', 'install', '-y', '-qq', 'ffmpeg'], timeout=600)
    ok = bool(shutil.which('ffmpeg'))
    say('ffmpeg ' + ('installed' if ok else 'missing: Video results may not play in some browsers'))
    return ok


# ---------------------------------------------------------------- 3. app

def load_space_app(app_dir):
    """Import the bundle's app.py (= tools/deploy/space_app.py) as a module; its rsa/ comes first on sys.path."""
    os.chdir(app_dir)                       # Gradio's share certificate and served examples live under cwd
    spec = importlib.util.spec_from_file_location('rsa_space_app', os.path.join(app_dir, 'app.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import rsa
    if os.path.commonpath([os.path.abspath(rsa.__file__), app_dir]) != app_dir:
        raise SystemExit(f'rsa was imported from {rsa.__file__}, not from the bundle {app_dir}')
    return mod


def launch(space, host, port, share):
    """The locked public UI, launched like space_app.main (same theme / css / js / head / options) plus share."""
    n = space.limit_threads()
    if n:
        say(f'CPU quota {n}: torch and OpenCV use {n} threads')
    space.model_cache.preload_models()      # background: CNN seams, SIFT references, detector + warm-up
    demo = space.lock_for_public(space.build_ui())
    demo.launch(server_name=host, server_port=port, share=share, inbrowser=False, inline=False,
                prevent_thread_lock=True, theme=space.THEME, css=space.CSS, js=space.JS, head=space.HEAD,
                footer_links=[], ssr_mode=False)
    return demo


def new_tunnel(demo):
    """Open a new share tunnel for the running server (when launch could not, or the link stopped answering)."""
    from gradio import networking
    url = networking.setup_tunnel(local_host=demo.server_name, local_port=demo.server_port,
                                  share_token=demo.share_token, share_server_address=None,
                                  share_server_tls_certificate=None)
    url = 'https://' + url.split('://', 1)[-1]
    demo.share_url = url
    return url


def url_ok(url, timeout=20):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'rsa-live-check'}),
                                    timeout=timeout) as r:
            return 200 <= r.status < 400
    except Exception:
        return False


# ---------------------------------------------------------------- 4. announce

class Relay:
    """Posts the link to https://ntfy.sh/<topic> (no account; the landing page and `live.py link` read it).
    A failure is logged and never stops the app."""

    def __init__(self, topic, base=NTFY, opener=None):
        self.topic = topic if topic and TOPIC_RE.match(topic) else None
        self.base = base.rstrip('/')
        self.opener = opener or urllib.request.urlopen

    def request(self, body, end_ts=None):
        headers = {'Title': NTFY_TITLE, 'User-Agent': 'rsa-live-kernel'}
        if end_ts:
            headers['Tags'] = f'rsa-live,end-{int(end_ts)}'
        return urllib.request.Request(f'{self.base}/{self.topic}', data=body.encode(), headers=headers,
                                      method='POST')

    def post(self, body, end_ts=None, tries=4):
        if not self.topic:
            return False
        if body != OFFLINE and not valid_link(body):
            say(f'relay: refusing to post {body!r} (not a gradio.live link)')
            return False
        for i in range(tries):
            try:
                with self.opener(self.request(body, end_ts), timeout=20) as r:
                    if 200 <= r.status < 300:
                        say(f'relay: posted {body} to ntfy')
                        return True
            except Exception as e:  # never crash the app over the relay
                say(f'relay: ntfy post failed ({type(e).__name__}: {e}); attempt {i + 1}/{tries}')
            if i < tries - 1:
                time.sleep(min(30, 3 * 2 ** i))
        return False


def write_link_file(work, link, end_ts, note=''):
    with open(os.path.join(work, LINK_FILE), 'w') as f:
        f.write(f'{link}\n')
        f.write(f'written {time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}; this run stops at about '
                f'{time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(end_ts))}\n{note}')


# ---------------------------------------------------------------- self-test

def self_test():
    """One Image example and one Thermal sample through the GUI handlers: proves the stack works on this image's
    torch / numpy / OpenCV (the GUI was developed on torch 2.2.2 / numpy 1.26). Prints, never raises."""
    try:
        from rsa.gui import helpers as gh
        from rsa.gui import image_tab, settings, thermal_tab
        photos = sorted(glob.glob(os.path.join(settings.ROOT, 'samples', 'road_*.jpg')))
        t = time.time()
        img, _, _ = image_tab.load_image_wh(photos[0], 'crop')
        paths = settings.BASE_CFG['paths']
        vals = [settings.DEFAULT_PARAMS[k] for k in gh.PARAM_KEYS]
        out = image_tab.analyze(img, image_tab.boxes_frame([]), True, True, True, True, False,
                                settings.DEFAULT_CONFIG, paths.get('lane_weights', ''),
                                paths.get('object_weights', ''), paths.get('refs', 'annotations/ref_signs'), 'cpu',
                                'detector', True, 0.4, 0.9, 16, *vals)
        boxes = out[3]
        labels = list(boxes['predicted_class']) if 'predicted_class' in getattr(boxes, 'columns', []) else []
        say(f'SELF-TEST image ok: {os.path.basename(photos[0])}, overlay {out[0].shape}, {len(boxes)} boxes '
            f'{labels[:8]}, {time.time() - t:.1f} s')
        t = time.time()
        sample = thermal_tab.thermal_samples()[0]
        res = thermal_tab.on_thermal(sample, 'detector')
        if res[0] is None:
            raise RuntimeError(f'thermal returned no overlay: {re.sub("<[^>]+>", " ", str(res[2]))[:300]}')
        say(f'SELF-TEST thermal ok: {os.path.basename(sample)}, overlay {res[0].shape}, {len(res[3])} boxes, '
            f'{time.time() - t:.1f} s')
        return True
    except Exception:
        say('SELF-TEST FAILED (the app keeps running; the traceback says what broke):')
        traceback.print_exc()
        sys.stdout.flush()
        return False


# ---------------------------------------------------------------- 5. serve

def serve(demo, args, relay, link, end_ts, sleep=time.sleep, clock=time.time):
    """Block until end_ts: reachability check every args.check_s, heartbeat, relay refresh, tunnel recovery."""
    fails, last_hb, last_post = 0, clock(), clock()
    while clock() < end_ts:
        sleep(min(args.check_s, max(1, end_ts - clock())))
        now = clock()
        if link:
            if url_ok(link):
                fails = 0
            else:
                fails += 1
                say(f'link check failed ({fails}/{FAILS_BEFORE_NEW_TUNNEL}): {link}')
                if fails >= FAILS_BEFORE_NEW_TUNNEL:
                    try:
                        link = new_tunnel(demo)
                        fails = 0
                        banner(link, 'NEW link: the old one stopped answering')
                        write_link_file(args.work, link, end_ts, 'a new tunnel replaced the first link\n')
                        relay.post(link, end_ts)
                        last_post = now
                    except Exception as e:
                        say(f'new tunnel failed: {type(e).__name__}: {e}')
        if now - last_hb >= args.heartbeat_min * 60:
            last_hb = now
            say(f'heartbeat: up {hms(now - T0)}, {hms(end_ts - now)} left | LIVE LINK: {link or "(local only)"}')
        if link and now - last_post >= args.relay_min * 60:
            last_post = now
            relay.post(link, end_ts, tries=2)
    return link


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='Serve the Road Scene Analyzer live demo from a Kaggle kernel')
    ap.add_argument('--bundle', help='app folder or rsa_live_app.zip (default: search /kaggle/input)')
    ap.add_argument('--config', help='live_config.json (default: search /kaggle/input)')
    ap.add_argument('--input-root', default=KAGGLE_INPUT, help=argparse.SUPPRESS)
    ap.add_argument('--work', default=KAGGLE_WORK, help='working folder (the app is copied to <work>/app)')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--hours', type=float, default=11.75, help='serve this long, then stop cleanly')
    ap.add_argument('--heartbeat-min', type=float, default=5.0)
    ap.add_argument('--relay-min', type=float, default=20.0, help='re-post the link to ntfy this often')
    ap.add_argument('--check-s', type=float, default=60.0, help='link reachability check interval')
    ap.add_argument('--local', '--no-share', dest='local', action='store_true',
                    help='testing: no share link, no pip install, nothing posted')
    ap.add_argument('--no-install', action='store_true', help='do not pip install gradio')
    ap.add_argument('--no-self-test', action='store_true')
    args, unknown = ap.parse_known_args(argv)     # tolerate launcher arguments (e.g. a notebook kernel's -f)
    if unknown:
        say(f'ignored arguments: {unknown}')
    return args


def main(argv=None):
    args = parse_args(argv)
    args.work = os.path.abspath(args.work)
    os.makedirs(args.work, exist_ok=True)
    os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
    end_ts = T0 + args.hours * 3600
    say(f'Road Scene Analyzer live demo: serving for {args.hours:g} h, until about '
        f'{time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(end_ts))}')

    src = find_bundle(args.bundle, args.input_root)
    say(f'bundle: {src}')
    app_dir = unpack(src, os.path.join(args.work, 'app'))
    cfg = load_config(args.config, args.input_root) or load_config(os.path.join(app_dir, CONFIG_NAME))
    relay = Relay(None if args.local else cfg.get('ntfy_topic'))
    say(f'app copied to {app_dir}; relay: {"ntfy topic set" if relay.topic else "off"}')

    print_versions()
    if not (args.local or args.no_install):
        ensure_gradio(args.work)
        ensure_ffmpeg()

    space = load_space_app(app_dir)
    import gradio
    say(f'gradio {gradio.__version__} from {os.path.dirname(gradio.__file__)}')
    demo = launch(space, args.host, args.port, share=not args.local)
    say(f'local URL: {demo.local_url}')

    link = None
    if not args.local:
        link = demo.share_url
        for i in range(5):
            if link:
                break
            time.sleep(10 * (i + 1))
            say(f'share link not created yet; new tunnel attempt {i + 1}/5')
            try:
                link = new_tunnel(demo)
            except Exception as e:
                say(f'tunnel attempt failed: {type(e).__name__}: {e}')
        if not link:
            demo.close()
            raise SystemExit('no share link after 6 attempts (gradio.live unreachable from this session?)')
        link = 'https://' + link.split('://', 1)[-1]
        banner(link, f'open it in any browser; it works until about '
                     f'{time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(end_ts))} (Kaggle CPU session limit)')
        write_link_file(args.work, link, end_ts)
        relay.post(link, end_ts)

    if not args.no_self_test:
        threading.Thread(target=self_test, name='rsa-self-test', daemon=True).start()

    try:
        link = serve(demo, args, relay, link, end_ts)
    except KeyboardInterrupt:
        say('interrupted')
    say('time is up: stopping the demo')
    if link:
        relay.post(OFFLINE, tries=2)
        write_link_file(args.work, f'(ended) {link}', end_ts)
    demo.close()
    os.chdir(args.work)
    shutil.rmtree(app_dir, ignore_errors=True)     # keep the saved Kaggle output small
    say('stopped cleanly')


if __name__ == '__main__':
    main()
