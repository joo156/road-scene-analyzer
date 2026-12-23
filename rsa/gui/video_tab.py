"""Video tab: annotate a dash-cam or phone clip with rsa.video.run_video (lanes + lane-departure warning,
proposals classified by our CNN, tracking) plus optional per-frame SIFT signs and distances, written as H.264
(avc1) mp4 so the browser plays it.

Safety features (configs/demo.yaml blocks fcw, egospeed, report): forward collision warning
(rsa.collision_warning) for any camera, ego speed (rsa.ego_speed) only with the calibrated TuSimple camera, and the
trip safety report (rsa.trip_report) built from the run's own outputs.
"""
from __future__ import annotations

import copy
import glob
import html
import logging
import os
import threading
import time

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from rsa import lanes as lanes_mod
from rsa import pipeline
from rsa import trip_report as report_mod
from rsa import video as video_mod
from rsa.gui import helpers as gh
from rsa.gui import kpi as ui_kpi
from rsa.gui import model_cache
from rsa.gui import settings
from rsa.gui.image_tab import (
    NO_CALIB, badge, box_distances, choose_camera, dist_label, draw_distance_label, horizon_mismatch, horizon_note,
    join_labels,
)
from rsa.gui.settings import DEFAULT_CONFIG, SAMPLES_DIR, _abs, detector_input_size, distance_cfg

log = logging.getLogger('rsa.app')


VIDEO_MS_PER_FRAME = 115  # measured mean of video.run_video on this Mac (runs/E7 runtime), for the time note


# ---------------------------------------------------------------- video tab

ROTATIONS = [('No rotation', 0), ('Rotate right 90°', 90), ('Rotate left 90°', 270), ('Rotate 180°', 180)]
FITS = [('Auto (letterbox if not 16:9)', 'auto'), ('Center crop to 16:9', 'crop'), ('Letterbox (pad) to 16:9', 'pad')]
CAMERA_PROBE_FRAMES = (0, 10, 20)  # first-frame indices tried by choose_camera (camera then fixed for the clip)


VIDEO_EXAMPLE_LABELS = {'video_traffic': 'Traffic (most cars)', 'video_lane_change': 'Lane changes',
                        'video_highway': 'Easy highway',
                        # rendered by tests/helpers/synthetic_road.py: TuSimple camera, ego 72 km/h, a car (sprite from
                        # annotations/sign_scenes/neg_04.jpg) closing in at 8 m/s, so the collision warning fires
                        'video_synthetic_collision': 'Synthetic: collision warning'}


def sample_videos() -> list:
    """Sample clips for the Video tab: samples/video_*.mp4 (in the repository; the TuSimple ones were made by
    tools/demo/make_sample_videos.py)."""
    return sorted(glob.glob(os.path.join(SAMPLES_DIR, 'video_*.mp4')))


def video_example_label(path) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    return VIDEO_EXAMPLE_LABELS.get(stem, stem.replace('_', ' '))


def video_time_note(max_frames, use_signs=False, sign_every=10):
    n = int(max_frames or 0)
    s = (f'About {n * VIDEO_MS_PER_FRAME / 1000:.0f} s for {n} frames ({VIDEO_MS_PER_FRAME} ms per frame on '
         'this Mac)')
    return s + (f', plus the sign search every {int(sign_every)} frames.' if use_signs else '.')


VIDEO_FEATURE_BLOCKS = ('fcw', 'egospeed', 'report')   # demo.yaml blocks of the video safety features


def video_cfg(cfg_path):
    """Pipeline config for video mode: the chosen config, with demo.yaml's ldw / video / distance blocks (and the
    fcw / egospeed / report blocks of the video safety features) when it has none, and absolute paths (rsa.video
    reads cfg['camera'] itself)."""
    cfg = copy.deepcopy(pipeline.load_config(_abs(cfg_path) or DEFAULT_CONFIG))
    for k in ('ldw', 'video', 'distance') + VIDEO_FEATURE_BLOCKS:
        if k in settings.BASE_CFG:
            cfg.setdefault(k, copy.deepcopy(settings.BASE_CFG[k]))
    cfg['camera'] = _abs(cfg['camera'])
    return cfg


def probe_frames(path, rot, fit, idx=CAMERA_PROBE_FRAMES):
    """(raw (w, h) after rotation, fit mode actually used, [prepared 1280x720 frames at idx])."""
    raw_wh, frames = None, []
    for k, raw in enumerate(video_mod.iter_frames(path, max(idx) + 1)):
        if raw is None:
            continue
        r = video_mod.rotate_frame(raw, rot)
        if raw_wh is None:
            raw_wh = (int(r.shape[1]), int(r.shape[0]))
            if fit == 'auto':
                fit = 'crop' if abs(raw_wh[0] / raw_wh[1] - 16 / 9) < 0.03 else 'pad'
        if k in idx:
            frames.append(video_mod.to_pipeline_frame(r, fit))
    return raw_wh, ('crop' if fit == 'auto' else fit), frames


def video_camera(frames, cfg, score):
    """The image tab's choose_camera on the first frames, once per clip. TuSimple camera if it gives both
    lanes on any probe frame; else the first auto vanishing-point camera that does; else TuSimple.
    Returns (cam dict, 'tusimple' | 'auto' | 'tusimple_fallback', vp or None)."""
    base = lanes_mod.load_camera(cfg['camera'])
    autos = []
    for f in frames:
        cam, label, vp = choose_camera(f, base, cfg, score, True, {})
        if label == 'slider':
            return base, 'tusimple', None
        if label == 'auto':
            autos.append((cam, vp))
    if autos:
        return autos[0][0], 'auto', autos[0][1]
    return base, 'tusimple_fallback', None


def make_video_hook(cfg, refs, sign_every, use_signs, use_dist, stats, use_gaps=False, live=None):
    """frame_hook for video.run_video: per-frame SIFT signs every sign_every frames (the image tab's code
    path, pipeline._sign_path; drawn until the next search and labeled untracked) and distance labels
    under tracked vehicles (only when the caller decided the camera is calibrated).
    live: the dict run_video updates with the ego speed (run_video(live=...)). When a speed-limit sign was matched
    within egospeed.limit_hold_s seconds and the ego speed is above it (+ limit_margin_kmh), an OVER LIMIT note is
    drawn and counted in stats['over_limit_frames'] (stats['limit'] = the last matched limit sign)."""
    from rsa import ego_speed
    classes = list(cfg['object']['classes'])
    last = {'signs': [], 'frame': None, 'limit': None}
    stats.update({'sign_runs': 0, 'sign_ms': [], 'sign_matches': 0, 'dist_ms': [], 'over_limit_frames': 0,
                  'limit': None})
    es = ego_speed.settings(cfg) or ego_speed.DEFAULTS

    def hook(img, frame, i, rows):
        if use_signs and refs and (i - 1) % max(1, int(sign_every)) == 0:
            t0 = time.perf_counter()
            info = {'path_status': {}, 'errors': {}}
            res = pipeline._sign_path(img, refs, cfg, {}, info)
            stats['sign_ms'].append((time.perf_counter() - t0) * 1000)
            stats['sign_runs'] += 1
            last['signs'] = [s for s in res if s.get('status') == 'matched' and s.get('corners_img') is not None]
            last['frame'] = i
            stats['sign_matches'] += len(last['signs'])
            for sg in last['signs']:
                lim = ego_speed.limit_from_ref(sg.get('ref_id'))
                if lim is not None:
                    last['limit'] = (lim, i, sg.get('ref_id'))
                    stats['limit'] = {'ref_id': sg.get('ref_id'), 'limit_kmh': lim, 'frame': i}
        for s in last['signs']:
            q = pipeline._finite_pts(s['corners_img'])
            if q is None or len(q) != 4:
                continue
            cv2.polylines(frame, [np.round(q).astype(np.int32)], True, pipeline.MAGENTA, 3, cv2.LINE_AA)
            bx, by = q.min(axis=0)
            bw, bh = q.max(axis=0) - q.min(axis=0)
            pipeline._put_label(frame, f"sign {s.get('ref_id')} (per-frame, untracked, f{last['frame']})",
                                (bx, by, bw, bh), pipeline.MAGENTA)
        if use_dist:
            veh = [r for r in rows if r['label'] < len(classes) and classes[r['label']] != 'background']
            if veh:
                t0 = time.perf_counter()
                b = pd.DataFrame([{k: r[k] for k in ('x', 'y', 'width', 'height')} for r in veh])
                ds = box_distances(b, [classes[r['label']] for r in veh], cfg, gh.PIPELINE_WH)
                from rsa import distance as distance_mod
                labs = [classes[r['label']] for r in veh]
                gs = (distance_mod.lead_gaps(ds, labs, distance_cfg(cfg)) if use_gaps
                      else [{'gap_m': np.nan}] * len(ds))
                for r, d, g in zip(veh, ds, gs):
                    draw_distance_label(frame, (r['x'], r['y'], r['width'], r['height']),
                                        join_labels(dist_label(d), distance_mod.gap_label(g)))
                stats['dist_ms'].append((time.perf_counter() - t0) * 1000)
        if live is not None and last['limit'] is not None:
            lim, f_seen, ref = last['limit']
            fps = float(live.get('fps') or 20.0)
            v = live.get('speed_kmh')
            if (i - f_seen) / fps <= float(es.get('limit_hold_s', 10.0)) and \
                    ego_speed.over_limit(v, lim, es.get('limit_margin_kmh', 3.0)):
                stats['over_limit_frames'] += 1
                text = f'OVER LIMIT {lim / ego_speed.MPH_TO_KMH:.0f} mph: {v:.0f} km/h > {lim:.0f} km/h'
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                y0 = frame.shape[0] - th - 30
                cv2.rectangle(frame, (12, y0), (12 + tw + 16, y0 + th + 16), (0, 140, 255), -1)
                cv2.putText(frame, text, (20, y0 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        return frame
    return hook


def video_safety_lines(summ, calibrated, horizon_off=False, horizon_y=None) -> list:
    """Status cards of the video safety features from run_video's summary: collision warning (rsa.collision_warning) and ego
    speed (rsa.ego_speed; metres only for the calibrated camera, else n/a). Empty when the config has neither."""
    out = []
    f = summ.get('fcw')
    if f is not None:
        low = f.get('min_ttc_s')
        out.append(badge('warn' if f['episodes'] else 'ok',
                         f"Collision warning: {f['episodes']} episode(s), {f['frames_warning']} frame(s) with the "
                         f"banner (time-to-collision below {f['threshold_s']:.1f} s for a vehicle in the ego path, "
                         f"from the growth of its detector box over {f.get('window_s', 1.0):g} s; no metres needed). "
                         + (f'Lowest in-path TTC {low:.1f} s. ' if low is not None else 'No in-path vehicle was '
                            'closing in. ') + 'Not validated on real driving footage.'))
    e = summ.get('egospeed')
    if e is not None:
        if not calibrated:
            note = (horizon_note(horizon_y)[0].upper() + horizon_note(horizon_y)[1:] + '. ') if horizon_off else ''
            out.append(badge('info', f'Ego speed: {NO_CALIB}. {note}Metres need 1280x720 TuSimple-like footage with '
                             'the TuSimple camera.'))
        elif e.get('mean_kmh') is None:
            out.append(badge('warn', 'Ego speed: no estimate (too few road points could be tracked).'))
        else:
            out.append(badge('ok', f"Ego speed: mean {e['mean_kmh']:.0f} km/h (min {e['min_kmh']:.0f}, max "
                             f"{e['max_kmh']:.0f}; {e['frames_with_speed']} of {summ['n_frames']} frames) from the "
                             'motion of tracked road points on the calibrated ground plane (flat road assumed, '
                             'approximate).'))
    return out


def _episodes(warn):
    """Number of lane-departure warning episodes (runs of consecutive non-zero warning frames)."""
    w = np.asarray(warn, int) != 0
    return int(np.sum(w[1:] & ~w[:-1]) + (1 if len(w) and w[0] else 0))


REPORT_NAME = 'trip_report.html'
REPORT_IDLE = ('<div class="rsa-report-empty"><p class="rsa-help">The trip safety report appears here after a clip is '
               'processed: lane departures, collision warnings with the lowest time-to-collision, the speed timeline '
               'and a snapshot per event. It is also in Downloads as one self-contained HTML file.</p></div>')


def report_preview(files) -> str:
    """The trip report (the .html among on_video's files) shown inline: a sandboxed iframe whose srcdoc is the
    whole self-contained document (no scripts, no network), so no file route is needed. Idle text without one."""
    paths = [f if isinstance(f, str) else getattr(f, 'name', None) or (f or {}).get('path') for f in (files or [])]
    rep = next((p for p in paths if p and str(p).endswith('.html') and os.path.exists(p)), None)
    if rep is None:
        return REPORT_IDLE
    with open(rep, encoding='utf-8') as f:
        doc = f.read()
    return (f'<iframe class="rsa-report-frame" title="Trip safety report" sandbox="" loading="lazy" '
            f'style="width:100%;height:720px;border:0;border-radius:14px;background:#05070d;display:block" '
            f'srcdoc="{html.escape(doc, quote=True)}"></iframe>')


# Stop button: one threading.Event per browser session (gr.Request.session_hash; 'local' without a request), so a
# Stop in one browser tab never stops another tab's run. on_video_g clears it when a run starts; run_video checks it
# before each frame and ends cleanly (the frames done so far are kept and shown).
_STOP_EVENTS: dict = {}
_STOP_LOCK = threading.Lock()


def _session_key(request) -> str:
    return getattr(request, 'session_hash', None) or 'local'


def stop_event(request=None) -> threading.Event:
    """The stop flag of this browser session (created on first use)."""
    with _STOP_LOCK:
        return _STOP_EVENTS.setdefault(_session_key(request), threading.Event())


def on_video_stop(request: gr.Request = None):
    """Stop button: ask this session's running video to stop after the current frame. Runs outside the queue
    (queue=False), so it is handled at once while the video is still processing."""
    stop_event(request).set()


def on_video_g(use_gaps, path, every, max_frames, proposer, rot, fit, use_signs, sign_every, use_dist,
               cfg_path, lane_w, obj_w, refs_dir, progress=gr.Progress(), request: gr.Request = None):
    """UI entry: the "Gap to car ahead" checkbox first, then the on_video inputs. Returns on_video's four outputs
    plus the inline trip-report preview (report_preview of its files). The session's Stop flag is reset here and
    passed on, so the Stop button can end this run early."""
    ev = stop_event(request)
    ev.clear()
    out = on_video(path, every, max_frames, proposer, rot, fit, use_signs, sign_every, use_dist,
                   cfg_path, lane_w, obj_w, refs_dir, progress=progress, use_gaps=bool(use_gaps),
                   should_stop=ev.is_set)
    return (*out, report_preview(out[1]))


def on_video(path, every, max_frames, proposer, rot, fit, use_signs, sign_every, use_dist,
             cfg_path, lane_w, obj_w, refs_dir, progress=gr.Progress(), use_gaps=False, should_stop=None):
    """Video tab: annotate an uploaded clip. should_stop: optional callable (the Stop button); when it turns True the
    run ends after the current frame and the outputs cover the frames processed so far. Outputs: annotated mp4, [tracks CSV, frames CSV, trip report HTML],
    summary HTML, track table.

    Outputs go to new_run_dir() (one folder per run under the GUI process root, only the newest KEEP_RUN_DIRS kept,
    removed at exit). The COCO proposer runs at the GUI input size (gui.detector_min_size). Safety features
    (configs/demo.yaml blocks fcw, egospeed, report): forward collision warning (rsa.collision_warning) for any camera; ego
    speed (rsa.ego_speed) only with the calibrated TuSimple camera, the same rule as the distances
    (camera_is_calibrated: TuSimple camera on a 1280x720 clip, and horizon_mismatch); the trip safety report
    (rsa.trip_report) from the run's own outputs."""
    if not path:
        return (None, None, badge('warn', 'Upload a video first (mp4 or mov).'), None)
    t_all = time.perf_counter()
    try:
        cfg = video_cfg(cfg_path)
        progress(0, desc='Loading models')
        models_ = model_cache.get_video_models(cfg, lane_w, obj_w)
        progress(0, desc='Choosing the camera on the first frames')
        raw_wh, fit_used, probes = probe_frames(path, int(rot or 0), fit)
        if raw_wh is None:
            return (None, None, badge('bad', 'Could not read any frame of this video (codec not supported by '
                                      'OpenCV?). Try an H.264 mp4.'), None)
        cam, cam_label, vp = video_camera(probes, cfg, models_[0])
        calibrated = cam_label == 'tusimple' and raw_wh == gh.PIPELINE_WH
        horizon_off, horizon_y = horizon_mismatch(probes) if calibrated else (False, None)
        calibrated = calibrated and not horizon_off
        cfg['video']['clean_proposals'] = True  # hood and part-duplicate filter (GUI only)
        cfg['video']['detector_min_size'] = detector_input_size(cfg)   # same detector input size as the image tab
        ldw_off = cam_label == 'tusimple_fallback'  # no camera gave both lanes on the probes: offsets are guesses
        if ldw_off:
            cfg['ldw']['threshold_m'] = float('inf')  # banner never fires; the offset readout stays for reference
        refs = model_cache.get_refs(refs_dir, cfg) if use_signs else None
        stats: dict = {}
        live: dict = {}   # ego speed per frame, shared by run_video and the hook (over-the-limit note)
        hook = make_video_hook(cfg, refs, sign_every, bool(use_signs), bool(use_dist) and calibrated, stats,
                               use_gaps=bool(use_gaps), live=live)
        out_dir = model_cache.new_run_dir()   # was tempfile.mkdtemp per run, never deleted
        out_path = os.path.join(out_dir, 'annotated.mp4')
        speed_cam = model_cache.distance_camera(cfg) if calibrated and cfg.get('egospeed') else None
        want_report = bool((cfg.get('report') or {}).get('enabled', False))

        def prog(i, n):
            progress((i, n) if n else None, desc=f'Frame {i}' + (f' of {n}' if n else ''), unit='frames')
        summ = video_mod.run_video(cfg, path, out_path, propose_every=int(every), max_frames=int(max_frames),
                                   proposer=proposer, models_=models_, progress=prog, fit=fit_used,
                                   rotate=int(rot or 0), cam=None if cam_label != 'auto' else cam,
                                   fourcc='avc1', fallback_fourcc='mp4v', frame_hook=hook, speed_camera=speed_cam,
                                   snapshots=want_report, live=live, should_stop=should_stop)
    except Exception as e:  # say what failed instead of a red Error badge
        log.exception('video failed')
        return (None, None, badge('bad', f'Video processing failed: {html.escape(type(e).__name__)}: '
                                  f'{html.escape(str(e))}'), None)
    if summ.get('stopped') and not summ['n_frames']:
        return (None, None, badge('warn', 'Stopped before the first frame was processed; nothing to show.'), None)
    frames = pd.read_csv(summ['frames_csv'])
    n_warn = int((frames['warning'] != 0).sum()) if len(frames) else 0
    n_ep = _episodes(frames['warning']) if len(frames) else 0
    ts = summ['tracks']
    st = summ.get('ms_per_stage', {})
    stage_txt = ', '.join(f'{k} {v:.0f}' for k, v in st.items() if k != 'total')
    cam_txt = {'tusimple': 'TuSimple camera (camera_tusimple.yaml)',
               'auto': (f'auto vanishing point camera at ({vp[0]:.0f}, {vp[1]:.0f}), chosen on the first frames '
                        'because the TuSimple trapezoid did not give both lanes') if vp else '',
               'tusimple_fallback': 'TuSimple camera; the auto vanishing point camera did not give both lanes '
                                    'on the first frames either, so lanes may be missing'}[cam_label]
    fit_txt = {'crop': 'center-cropped', 'pad': 'letterboxed'}[fit_used]
    stop_line = ([badge('warn', f"Stopped by you after {summ['n_frames']} frames: the video, tables and report "
                        'below cover only those frames.')] if summ.get('stopped') else [])
    lines = [*stop_line, badge('ok', f"Processed {summ['n_frames']} frames ({raw_wh[0]}x{raw_wh[1]}"
                   + (f', rotated {int(rot)}°' if rot else '') + f', {fit_txt} to 1280x720) at '
                   f"{summ['ms_per_frame']:.0f} ms per frame (median {summ['ms_per_frame_median']:.0f}); "
                   f'total {time.perf_counter() - t_all:.1f} s. Video codec: {summ.get("fourcc")}.'),
             badge('info', f'Camera: {cam_txt}.'),
             badge('info', 'Lane departure: switched off for this clip, because no camera gave both lane '
                   'boundaries on the first frames (warnings would be guesses).') if ldw_off else
             badge('warn' if n_warn else 'ok', f'Lane departure: {n_ep} warning episode(s), {n_warn} frame(s) '
                   f"with the banner (threshold {summ['ldw']['threshold_m']:.2f} m, hysteresis {summ['ldw']['k']} "
                   'frames; assumes the camera on the vehicle centre line).'
                   + ('' if calibrated else ' Not verified for this camera: the metre scale is the TuSimple '
                      "camera's, so treat these warnings as unreliable.")),
             *video_safety_lines(summ, calibrated, horizon_off, horizon_y),
             badge('info', f"Tracks: {ts['n_tracks_all']} in total, {ts['n_tracks']} seen at least twice "
                   f"(proposals every {summ['propose_every']} frames by the {summ['proposer']}; class = mean of "
                   'our CNN calibrated probabilities per track).')]
    if use_signs:
        if not refs:
            lines.append(badge('warn', f'Signs: no reference images in {html.escape(str(refs_dir))}.'))
        else:
            ms = float(np.mean(stats['sign_ms'])) if stats['sign_ms'] else float('nan')
            lines.append(badge('info', f"Signs: SIFT searched every {int(sign_every)} frames ({stats['sign_runs']} "
                               f"runs, {ms:.0f} ms each, about {ms / max(1, int(sign_every)):.0f} ms per frame on "
                               f"average); {stats['sign_matches']} matches. Sign boxes are per-frame and untracked."))
    if use_signs and stats.get('limit'):
        lm = stats['limit']
        lim_txt = f"{lm['limit_kmh'] / 1.609344:.0f} mph = {lm['limit_kmh']:.0f} km/h"
        if speed_cam is None:
            lines.append(badge('info', f"Speed limit: {html.escape(str(lm['ref_id']))} sign ({lim_txt}) matched at frame "
                               f"{lm['frame']}; the ego speed is n/a for this camera, so it was not compared."))
        else:
            n_over = int(stats.get('over_limit_frames', 0))
            lines.append(badge('warn' if n_over else 'ok',
                               f"Speed limit: {html.escape(str(lm['ref_id']))} sign ({lim_txt}) matched at frame "
                               f"{lm['frame']}; the ego speed was above it in {n_over} frame(s) (OVER LIMIT note).")
                         )
    if use_dist and not calibrated:
        lines.append(badge('info', f'Distances: {NO_CALIB}. ' + (horizon_note(horizon_y)[0].upper() + horizon_note(horizon_y)[1:] + '. '
                           if horizon_off else '') + 'Metres need 1280x720 TuSimple-like footage with the '
                           'TuSimple camera.'))
    elif use_dist:
        lines.append(badge('ok', 'Distances: metres under each tracked vehicle (flat-road ground plane of the '
                           'calibrated TuSimple camera, approximate).'))
    files = [summ['tracks_csv'], summ['frames_csv']]
    if want_report:
        try:
            meta = {'clip': os.path.basename(str(path)), 'camera': cam_txt, 'calibrated': speed_cam is not None,
                    'source_wh': raw_wh}
            rep = report_mod.build_report(summ, os.path.join(os.path.dirname(out_path), REPORT_NAME), meta)
            files.append(rep)
            n_ev = int((summ.get('fcw') or {}).get('episodes', 0)) + n_ep
            lines.append(badge('ok', f'Trip report: ready in the Report tab and Downloads ({n_ev} event(s), '
                               f"{len(summ.get('snapshots') or [])} snapshot(s); one self-contained HTML file)."))
        except Exception as e:  # the video and CSVs are still valid; say what failed
            log.exception('trip report failed')
            lines.append(badge('warn', f'Trip report: could not be written ({html.escape(type(e).__name__)}: '
                               f'{html.escape(str(e))}).'))
    lines.append(f'<div class="rsa-time">Mean ms per stage: {html.escape(stage_txt)}</div>')
    tl = pd.DataFrame(summ.get('track_list') or [])
    if len(tl):
        tl = tl[['track_id', 'label', 'prob', 'first_frame', 'last_frame', 'n_obs']]
        is_bg = tl['label'] == 'background'          # drawn thin grey in the video; listed last here
        tl = (tl.assign(_bg=is_bg).sort_values(['_bg', 'n_obs'], ascending=[True, False]).drop(columns='_bg')
              .reset_index(drop=True))
        tl.loc[tl['label'] == 'background', 'label'] = 'background (not a vehicle)'
        tl['prob'] = tl['prob'].astype(float).round(3)
    return out_path, files, '\n'.join(lines), tl


def video_kpi_ui(status_html, track_table=None):
    """Video KPI cards (frames, speed, tracks, lane departure) from on_video's summary HTML and track table."""
    return ui_kpi.kpi_html(ui_kpi.video_kpis(status_html, track_table))
