"""Trip safety report: one self-contained HTML file per video run (inline CSS, images as base64, no external URL).

Every number in the report is read from the run's own outputs, nothing is recomputed from the video:
  * rsa.video.run_video's summary dict (n_frames, fps, ms per frame, proposer, the fcw / egospeed summaries,
    snapshots, track_list),
  * its frames CSV (per-frame lane-departure warning and offset, fcw_warning, fcw_min_ttc_s, fcw_track_id, speed_kmh),
  * the event snapshots run_video wrote where a warning switched on (snapshots=True).
Episodes are runs of consecutive warning frames (the banner frames). Times are frame / fps (s), frame 1 = 0.05 s
at 20 fps. The speed chart is a small matplotlib PNG (Agg backend) in the app's dark style.
"""
from __future__ import annotations

import base64
import html
import io
import os
import time

import numpy as np
import pandas as pd

BG, SURFACE, LINE = '#05070d', '#0d1322', '#1e2638'
TEXT, TEXT_2, TEXT_3 = '#e7ecf5', '#a7b2c4', '#8d9ab0'
CYAN, WARN, BAD, OK = '#22d3ee', '#fbbf24', '#f87171', '#34d399'

CSS = f"""
:root {{ color-scheme: dark; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: {BG}; color: {TEXT}; font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI",
  Roboto, "Helvetica Neue", Arial, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 28px 22px 40px; }}
header {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap;
  padding-bottom: 18px; border-bottom: 1px solid {LINE}; }}
h1 {{ margin: 0; font-size: 24px; letter-spacing: -.01em; }}
h1 span {{ background: linear-gradient(115deg, #22d3ee, #818cf8 55%, #c084fc); -webkit-background-clip: text;
  background-clip: text; color: transparent; }}
h2 {{ margin: 30px 0 12px; font-size: 15px; text-transform: uppercase; letter-spacing: .06em; color: {TEXT_2}; }}
.sub {{ color: {TEXT_3}; font-size: 13px; margin: 4px 0 0; }}
.tiles {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 20px; }}
.tile {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px; }}
.tile b {{ display: block; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: {TEXT_2};
  font-weight: 600; }}
.tile .v {{ font-size: 28px; font-weight: 700; margin-top: 6px; font-variant-numeric: tabular-nums; }}
.tile .v small {{ font-size: 14px; color: {TEXT_3}; font-weight: 600; margin-left: 3px; }}
.tile .s {{ color: {TEXT_3}; font-size: 12.5px; margin-top: 4px; }}
.tile[data-tone=warn] {{ border-top: 2px solid {WARN}; }} .tile[data-tone=bad] {{ border-top: 2px solid {BAD}; }}
.tile[data-tone=ok] {{ border-top: 2px solid {OK}; }} .tile[data-tone=accent] {{ border-top: 2px solid {CYAN}; }}
.tile[data-tone=off] {{ border-top: 2px solid {LINE}; }}
table {{ width: 100%; border-collapse: collapse; background: {SURFACE}; border: 1px solid {LINE};
  border-radius: 12px; overflow: hidden; font-variant-numeric: tabular-nums; }}
th, td {{ text-align: left; padding: 9px 12px; border-bottom: 1px solid {LINE}; vertical-align: middle; }}
th {{ color: {TEXT_2}; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; font-weight: 600; }}
tr:last-child td {{ border-bottom: 0; }}
td.num, th.num {{ text-align: right; }}
.kind {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
.kind.ldw {{ background: rgba(251, 191, 36, .14); color: {WARN}; }}
.kind.fcw {{ background: rgba(248, 113, 113, .16); color: {BAD}; }}
.snap {{ width: 220px; max-width: 100%; border-radius: 8px; border: 1px solid {LINE}; display: block; }}
.chart {{ width: 100%; border-radius: 12px; border: 1px solid {LINE}; display: block; }}
dl {{ display: grid; grid-template-columns: max-content 1fr; gap: 6px 18px; margin: 0; background: {SURFACE};
  border: 1px solid {LINE}; border-radius: 12px; padding: 14px 16px; }}
dt {{ color: {TEXT_2}; }} dd {{ margin: 0; }}
.empty {{ color: {TEXT_3}; background: {SURFACE}; border: 1px dashed {LINE}; border-radius: 12px; padding: 14px 16px; }}
.note {{ color: {TEXT_3}; font-size: 12.5px; margin-top: 26px; border-top: 1px solid {LINE}; padding-top: 14px; }}
@media (max-width: 720px) {{ .tiles {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} .snap {{ width: 150px; }} }}
"""


# ---------------------------------------------------------------- numbers from the run outputs

def _runs(flags) -> list[tuple[int, int]]:
    """(start, end) 1-based frame indices of runs of True."""
    f = np.asarray(flags, bool)
    out, start = [], None
    for i, v in enumerate(f, start=1):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(f)))
    return out


def ldw_episodes(frames: pd.DataFrame, fps) -> list[dict]:
    """Lane-departure episodes from the frames CSV 'warning' column (-1 left, +1 right, 0 off)."""
    if not len(frames) or 'warning' not in frames:
        return []
    w = pd.to_numeric(frames['warning'], errors='coerce').fillna(0).to_numpy()
    off = pd.to_numeric(frames.get('offset_m', pd.Series(np.nan, index=frames.index)), errors='coerce').to_numpy()
    eps = []
    for a, b in _runs(w != 0):
        seg = np.abs(off[a - 1:b])
        eps.append({'kind': 'ldw', 'start_frame': a, 'end_frame': b, 'start_s': a / fps, 'end_s': b / fps,
                    'side': 'left' if w[a - 1] < 0 else 'right',
                    'max_offset_m': float(np.nanmax(seg)) if np.isfinite(seg).any() else None})
    return eps


def fcw_episodes(frames: pd.DataFrame, fps) -> list[dict]:
    """Collision-warning episodes from the frames CSV: banner runs, min TTC and the track with it."""
    if not len(frames) or 'fcw_warning' not in frames:
        return []
    flag = frames['fcw_warning'].astype(str).str.lower().isin(['true', '1', '1.0']).to_numpy()
    ttc = pd.to_numeric(frames['fcw_min_ttc_s'], errors='coerce').to_numpy()
    tid = pd.to_numeric(frames['fcw_track_id'], errors='coerce').to_numpy()
    eps = []
    for a, b in _runs(flag):
        seg = ttc[a - 1:b]
        e = {'kind': 'fcw', 'start_frame': a, 'end_frame': b, 'start_s': a / fps, 'end_s': b / fps,
             'min_ttc_s': None, 'track_id': None}
        if np.isfinite(seg).any():
            k = int(np.nanargmin(seg))
            e['min_ttc_s'] = float(seg[k])
            e['track_id'] = int(tid[a - 1 + k]) if np.isfinite(tid[a - 1 + k]) else None
        eps.append(e)
    return eps


def speed_stats(frames: pd.DataFrame) -> dict | None:
    """min / mean / max of the smoothed speed column (km/h); None if there is no finite value."""
    if 'speed_kmh' not in frames:
        return None
    v = pd.to_numeric(frames['speed_kmh'], errors='coerce').to_numpy()
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return {'min': float(v.min()), 'mean': float(v.mean()), 'max': float(v.max()), 'n': int(len(v))}


def class_counts(summary) -> dict:
    """Tracks seen at least twice per final class (summary['track_list'], else the tracks CSV)."""
    tl = summary.get('track_list')
    if tl is None and summary.get('tracks_csv') and os.path.exists(summary['tracks_csv']):
        tr = pd.read_csv(summary['tracks_csv'])
        if len(tr):
            obs = tr[tr['observed'].astype(str).str.lower() == 'true'].groupby('track_id').size()
            last = tr.groupby('track_id')['label_name'].last()
            tl = [{'label': last[k], 'n_obs': int(obs.get(k, 0))} for k in last.index]
    counts: dict = {}
    for t in tl or []:
        if int(t.get('n_obs', 0)) >= 2:
            counts[t['label']] = counts.get(t['label'], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (kv[0] == 'background', -kv[1], kv[0])))


# ---------------------------------------------------------------- pictures

def _b64(data: bytes, mime: str) -> str:
    return f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')


def speed_chart_png(frames: pd.DataFrame, fps, ldw_eps, fcw_eps, calibrated=True) -> bytes:
    """PNG bytes: smoothed speed (km/h) over time, lane-departure (amber) and collision-warning (red) episodes
    shaded behind it. Without a speed (uncalibrated camera) only the episode bands on the time axis."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    n = len(frames)
    t = np.arange(1, n + 1) / float(fps)
    sp = (pd.to_numeric(frames['speed_kmh'], errors='coerce').to_numpy() if 'speed_kmh' in frames
          else np.full(n, np.nan))
    has_speed = calibrated and np.isfinite(sp).any()
    fig, ax = plt.subplots(figsize=(9.2, 2.9 if has_speed else 1.5), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for e in ldw_eps:
        ax.axvspan(e['start_s'] - 0.5 / fps, e['end_s'] + 0.5 / fps, color=WARN, alpha=.22, lw=0)
    for e in fcw_eps:
        ax.axvspan(e['start_s'] - 0.5 / fps, e['end_s'] + 0.5 / fps, color=BAD, alpha=.30, lw=0)
    if has_speed:
        ax.plot(t, sp, color=CYAN, lw=2, solid_capstyle='round')
        hi = np.nanmax(sp)
        ax.set_ylim(0, max(10.0, hi * 1.15))
        ax.set_ylabel('km/h', color=TEXT_2, fontsize=9)
        ax.grid(axis='y', color=LINE, lw=.8)
    else:
        ax.set_yticks([])
        ax.text(.5, .5, 'speed n/a (uncalibrated camera)' if not calibrated else 'no speed estimate',
                transform=ax.transAxes, ha='center', va='center', color=TEXT_3, fontsize=10)
    ax.set_xlim(0, max(t[-1] if n else 1.0, 1.0 / fps))
    ax.set_xlabel('time (s)', color=TEXT_2, fontsize=9)
    ax.tick_params(colors=TEXT_3, labelsize=8.5, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = []
    if ldw_eps:
        handles.append(Patch(color=WARN, alpha=.45, label='lane departure'))
    if fcw_eps:
        handles.append(Patch(color=BAD, alpha=.55, label='collision warning'))
    if handles:
        leg = ax.legend(handles=handles, loc='lower left', frameon=False, fontsize=8.5, ncol=len(handles))
        for txt in leg.get_texts():
            txt.set_color(TEXT_2)
    fig.tight_layout(pad=.6)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def _snapshot(summary, kind, frame) -> str | None:
    for s in summary.get('snapshots') or []:
        if s.get('kind') == kind and int(s.get('frame', -1)) == int(frame) and os.path.exists(s.get('path', '')):
            with open(s['path'], 'rb') as f:
                return _b64(f.read(), 'image/jpeg')
    return None


# ---------------------------------------------------------------- HTML

def _fmt(v, nd=1, unit=''):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '—'
    return f'{v:.{nd}f}{unit}'


def _tile(label, value, unit='', sub='', tone='accent'):
    u = f'<small>{html.escape(unit)}</small>' if unit else ''
    return (f'<div class="tile" data-tone="{tone}"><b>{html.escape(label)}</b><div class="v">{html.escape(str(value))}'
            f'{u}</div><div class="s">{html.escape(sub)}</div></div>')


def build_report(summary, out_html, meta=None) -> str:
    """Write the trip safety report for one run_video summary (with frames_csv) to out_html; returns the path.

    meta (optional, from the caller, shown verbatim): {'clip': file name, 'camera': camera description,
    'calibrated': bool (metric camera), 'source_wh': (w, h), 'notes': [extra lines]}."""
    meta = dict(meta or {})
    frames = pd.read_csv(summary['frames_csv']) if summary.get('frames_csv') and os.path.exists(
        summary['frames_csv']) else pd.DataFrame()
    fps = float(summary.get('fps') or 20.0)
    n = int(summary.get('n_frames') or len(frames))
    dur = n / fps if fps else float('nan')
    ldw_eps, fcw_eps = ldw_episodes(frames, fps), fcw_episodes(frames, fps)
    es = summary.get('egospeed') or {}
    calibrated = bool(meta.get('calibrated', es.get('calibrated', False)))
    sp = speed_stats(frames) if calibrated else None
    counts = class_counts(summary)
    fc = summary.get('fcw') or {}
    ttc_all = [e['min_ttc_s'] for e in fcw_eps if e['min_ttc_s'] is not None]

    tiles = [
        _tile('Lane departures', len(ldw_eps), sub=f"{int((pd.to_numeric(frames.get('warning', pd.Series(dtype=float)), errors='coerce').fillna(0) != 0).sum())} frames with the banner",
              tone='warn' if ldw_eps else 'ok'),
        _tile('Collision warnings', len(fcw_eps) if 'fcw_warning' in frames else '—',
              sub=(f'TTC < {fc.get("threshold_s", 2.5):.1f} s, in-path vehicle' if 'fcw_warning' in frames
                   else 'not computed'), tone='bad' if fcw_eps else ('ok' if 'fcw_warning' in frames else 'off')),
        _tile('Min TTC', _fmt(min(ttc_all)) if ttc_all else '—', 's' if ttc_all else '',
              sub='during a warning' if ttc_all else 'no warning', tone='bad' if ttc_all else 'off'),
        _tile('Mean speed', _fmt(sp['mean'], 0) if sp else 'n/a', 'km/h' if sp else '',
              sub=f"{sp['min']:.0f} to {sp['max']:.0f} km/h" if sp else
              ('uncalibrated camera' if not calibrated else 'no estimate'), tone='accent' if sp else 'off'),
    ]
    ms = summary.get('ms_per_frame')
    msm = summary.get('ms_per_frame_median')
    clip = html.escape(str(meta.get('clip') or os.path.basename(str(summary.get('src', 'clip')))))
    src_wh = meta.get('source_wh')
    rows = [('Clip', clip),
            ('Frames', f'{n} ({_fmt(dur, 1)} s at {fps:g} fps)'),
            ('Source size', f'{src_wh[0]}x{src_wh[1]}' if src_wh else '—'),
            ('Camera', html.escape(str(meta.get('camera') or '—'))),
            ('Metric camera', 'yes (calibrated TuSimple camera): speed in km/h' if calibrated else
             'no: speed n/a (uncalibrated camera)'),
            ('Processing', f'{_fmt(ms, 0)} ms per frame (median {_fmt(msm, 0)})'),
            ('Vehicle proposals', f"every {summary.get('propose_every', '—')} frames by the "
                                  f"{html.escape(str(summary.get('proposer', '—')))}; class = our CNN")]
    dl = ''.join(f'<dt>{k}</dt><dd>{v}</dd>' for k, v in rows)

    chart = _b64(speed_chart_png(frames, fps, ldw_eps, fcw_eps, calibrated), 'image/png') if len(frames) else None
    speed_line = (f"Speed (smoothed over {es.get('smooth_s', 1.0):g} s): min {sp['min']:.0f}, mean {sp['mean']:.0f}, "
                  f"max {sp['max']:.0f} km/h over {sp['n']} frames with an estimate." if sp else
                  'Speed: n/a (uncalibrated camera). Metres need 1280x720 TuSimple-like footage with the TuSimple '
                  'camera.' if not calibrated else 'Speed: no frame had enough road points for an estimate.')

    events = sorted(ldw_eps + fcw_eps, key=lambda e: (e['start_frame'], e['kind']))
    if events:
        trs = []
        for e in events:
            snap = _snapshot(summary, e['kind'], e['start_frame'])
            img = f'<img class="snap" src="{snap}" alt="frame {e["start_frame"]}">' if snap else '—'
            if e['kind'] == 'ldw':
                what = f"Lane departure {e['side']}" + (f", max offset {e['max_offset_m']:.2f} m"
                                                        if e.get('max_offset_m') is not None else '')
                tag = '<span class="kind ldw">Lane</span>'
            else:
                what = 'Collision warning' + (f", min TTC {e['min_ttc_s']:.1f} s" if e['min_ttc_s'] is not None
                                              else '') + (f", track #{e['track_id']}" if e['track_id'] else '')
                tag = '<span class="kind fcw">Collision</span>'
            trs.append(f"<tr><td>{tag}</td><td class='num'>{e['start_s']:.2f} s</td>"
                       f"<td class='num'>{e['end_s'] - e['start_s'] + 1 / fps:.2f} s</td>"
                       f"<td class='num'>{e['start_frame']}</td><td>{html.escape(what)}</td><td>{img}</td></tr>")
        ev_html = ('<table><tr><th>Event</th><th class="num">Start</th><th class="num">Duration</th>'
                   f'<th class="num">Frame</th><th>Details</th><th>Snapshot</th></tr>{"".join(trs)}</table>')
    else:
        ev_html = '<div class="empty">No lane-departure or collision warning in this clip.</div>'

    if counts:
        cl = ''.join(f"<tr><td>{html.escape('background (not a vehicle)' if k == 'background' else str(k))}</td>"
                     f"<td class='num'>{v}</td></tr>" for k, v in counts.items())
        cls_html = f'<table><tr><th>Class (our CNN)</th><th class="num">Tracks</th></tr>{cl}</table>'
    else:
        cls_html = '<div class="empty">No track was seen at least twice.</div>'

    notes = ['Episodes are runs of consecutive frames with the warning banner. Times are frame / fps.',
             'Collision warning: time-to-collision from the growth of a tracked vehicle box in the ego path '
             f"(TTC = distance / closing speed, no metres needed); threshold {fc.get('threshold_s', 2.5):g} s, "
             f"fitted over {fc.get('window_s', 1.0):g} s with at least {fc.get('min_obs', 4)} detector observations.",
             'Ego speed: median forward motion of road points on the flat-road ground plane of the calibrated camera.',
             'Lane departure: offset from the ego-lane centre with hysteresis; assumes the camera on the vehicle centre '
             'line and a 3.7 m lane.',
             'Not validated on real driving footage: there is no speed or time-to-collision ground truth in our data.']
    notes += [str(x) for x in meta.get('notes') or []]
    body = f"""<main>
<header><div><h1><span>Trip safety report</span></h1><p class="sub">{clip} · {n} frames · {_fmt(dur, 1)} s</p></div>
<p class="sub">Road Scene Analyzer · generated {time.strftime('%Y-%m-%d %H:%M')}</p></header>
<section class="tiles">{''.join(tiles)}</section>
<h2>Clip</h2><dl>{dl}</dl>
<h2>Speed and warnings over time</h2>
{f'<img class="chart" src="{chart}" alt="speed and warning timeline">' if chart else '<div class="empty">No frames.</div>'}
<p class="sub">{html.escape(speed_line)}</p>
<h2>Events</h2>{ev_html}
<h2>Tracks per class</h2>{cls_html}
<p class="sub">Tracks seen at least twice; class = argmax of the mean calibrated probabilities of our object CNN.</p>
<div class="note">{'<br>'.join(html.escape(x) for x in notes)}</div>
</main>"""
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width, initial-scale=1">'
           f'<title>Trip safety report · {clip}</title><style>{CSS}</style></head><body>{body}</body></html>')
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, 'w', encoding='utf-8') as f:
        f.write(doc)
    return out_html
