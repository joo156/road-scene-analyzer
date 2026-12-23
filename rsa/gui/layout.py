"""The Gradio Blocks layout: Image, Video and Thermal tabs, their components and the event wiring.

Look and feel live in rsa/gui/theme.py, rsa/gui/components.py, rsa/gui/kpi.py and rsa/gui/static/ (style.css,
head.css, thermal.css, app.js); nothing there changes a result. The handlers are in image_tab.py, video_tab.py and
thermal_tab.py.
"""
from __future__ import annotations

import glob
import os

import gradio as gr
import pandas as pd

from rsa import thermal as thermal_mod
from rsa.gui import components as ui_c
from rsa.gui import settings
from rsa.gui import theme
from rsa.gui.image_tab import (
    BOX_MODES, TABLE_COLS, analyze_ui_g, boxes_frame, geometry_note, kpi_ui, load_example_g, on_auto, on_box_select,
    on_clear_boxes, on_click, on_explain, on_redraw, on_reset_camera, on_save_camera, on_stages, on_upload,
)
from rsa.gui.settings import (
    BOX_HEADERS, DEFAULT_CONFIG, DEFAULT_PARAMS, DEMO_REFS, ROOT, SAMPLES_DIR, SIGN_EXAMPLES,
)
from rsa.gui.thermal_tab import (
    THERMAL_BOX_MODES, THERMAL_CFG, THERMAL_COLORMAPS, THERMAL_TIME_COLS, on_thermal, thermal_cards,
    thermal_enabled, thermal_kpi_ui, thermal_model_info, thermal_model_ui, thermal_samples,
)
from rsa.gui.video_tab import (
    FITS, REPORT_IDLE, ROTATIONS, on_video_g, on_video_stop, sample_videos, video_example_label, video_kpi_ui, video_time_note,
)


CSS = theme.css()
THEME = theme.make_theme()
JS = theme.js()     # optional motion layer: status pill, count-up, reveal, drag glow; the app works without it
HEAD = theme.head()


def build_ui():
    """Build the Blocks app (no launch), so tests can import and call the handlers directly.

    Layout per tab: an input card (drop zone, box mode, toggle chips, primary button) next to a viewer card
    with the KPI cards under it, then the status messages as Insights next to the detail tabs, and one
    collapsed Advanced settings panel with everything technical. Handlers, inputs and outputs are wired
    exactly as before; the KPI cards are refreshed by one extra .then() after each analysis."""
    lane_w0 = settings.BASE_CFG['paths'].get('lane_weights', '')
    obj_w0 = settings.BASE_CFG['paths'].get('object_weights', '')
    # Real references (MUTCD sign artwork from Wikimedia Commons, annotations/ref_signs/SOURCES.csv) by default;
    # the synthetic demo panels are only a fallback for a checkout without them.
    real_refs = settings.BASE_CFG['paths'].get('refs', 'annotations/ref_signs')
    has_real = os.path.isdir(os.path.join(ROOT, real_refs)) and any(
        f.lower().endswith(('.png', '.jpg', '.jpeg')) for f in os.listdir(os.path.join(ROOT, real_refs)))
    refs0 = real_refs if has_real else os.path.relpath(DEMO_REFS, ROOT)
    examples = sorted(glob.glob(os.path.join(SAMPLES_DIR, 'road_*.jpg'))) + [
        p for p in (os.path.join(ROOT, 'annotations', 'sign_scenes', f) for f in SIGN_EXAMPLES) if os.path.exists(p)]
    short = {'detector': 'Detector', 'sliding': 'Sliding window', 'manual': 'Manual'}
    box_choices = [(short.get(v, lab), v) for lab, v in BOX_MODES]
    rot_short = {0: 'None', 90: 'Right 90°', 270: 'Left 90°', 180: '180°'}
    rot_choices = [(rot_short.get(v, lab), v) for lab, v in ROTATIONS]
    fit_short = {'auto': 'Auto', 'crop': 'Crop', 'pad': 'Letterbox'}
    fit_choices = [(fit_short.get(v, lab), v) for lab, v in FITS]
    raw = dict(apply_default_css=False)  # our own markup: no prose defaults
    out_btns = ['download', 'fullscreen']
    thermal_on = thermal_enabled()        # thermal.enabled: false builds no Thermal tab at all

    with gr.Blocks(title='Road Scene Analyzer') as demo:
        img_state = gr.State(None)     # normalized 1280x720 BGR image
        click_state = gr.State([])     # pending corner clicks, 1280x720 frame
        rot_state = gr.State(0)        # clockwise rotation (deg) applied to the uploaded photo
        cam_state = gr.State(None)     # camera dict the last Analyze actually used (for the stage panels)
        src_state = gr.State(None)     # (w, h) of the photo before normalization (distance calibration rule)
        explain_state = gr.State({})   # classified rows of the box table, for Grad-CAM
        gr.HTML(ui_c.header_html(), elem_id='rsa-header', **raw)

        with gr.Tabs(elem_id='rsa-modes', overflow_behavior='wrap'):
            with gr.Tab('Image', id='image', elem_id='rsa-tab-image'):
                # ---------------------------------------------------------------- stage: input | viewer
                with gr.Row(equal_height=True, elem_classes='rsa-stage'):
                    with gr.Column(scale=5, min_width=320, elem_id='rsa-input', elem_classes='rsa-card'):
                        with gr.Row(elem_classes='rsa-head-row'):
                            gr.HTML(ui_c.card_head('01', 'Photo', 'Drop, paste or pick a road photo. Analysis '
                                                   'starts at once.'), scale=1, **raw)
                            rot_l = gr.Button('↺ Left', size='sm', scale=0, min_width=0, elem_classes='rsa-ghost')
                            rot_r = gr.Button('↻ Right', size='sm', scale=0, min_width=0, elem_classes='rsa-ghost')
                        upload = gr.Image(type='filepath', image_mode=None, sources=['upload', 'clipboard'],
                                          label='Road photo', show_label=False, height=250, elem_id='rsa-drop',
                                          elem_classes='rsa-drop',
                                          placeholder='# Drop a road photo here\nor click to browse, or paste')
                        ex = gr.Examples(examples=[[p] for p in examples], inputs=[upload],
                                         label='Try an example') if examples else None
                        box_mode = gr.Radio(box_choices, value='detector', label='Vehicle boxes',
                                            info='Our CNN names every box. Manual: click two corners in the '
                                                 'Road area view.', elem_classes='rsa-seg')
                        with gr.Row(elem_classes='rsa-chips'):
                            t_lanes = gr.Checkbox(True, label='Lanes', min_width=0)
                            t_objects = gr.Checkbox(True, label='Objects', min_width=0)
                            t_signs = gr.Checkbox(True, label='Signs', min_width=0)
                            t_cnn = gr.Checkbox(bool(settings.BASE_CFG['lane'].get('patch_filter', True)),
                                                label='CNN filter', min_width=0)
                            t_gaps = gr.Checkbox(False, label='Gap to car ahead', min_width=0)
                        # Boxes our CNN calls background are never drawn on the overlay (no toggle since
                        # 2026-12-23); the box table and the CSV still list them as 'rejected: background'.
                        hide_bg = gr.State(True)
                        gr.HTML(ui_c.help_text('<b>CNN filter</b>: our lane CNN cleans the lane candidates. '
                                               '<b>Gap</b>: needs the calibrated TuSimple camera.'), **raw)
                        run_btn = gr.Button('Analyze', variant='primary', size='lg', elem_id='rsa-analyze',
                                            elem_classes='rsa-primary')
                        # shown only while a photo is analysed (body.rsa-busy-image, set by static/app.js)
                        stop_btn = gr.Button('Stop analysis', variant='stop', size='lg', elem_id='rsa-istop',
                                             elem_classes='rsa-stop')
                    with gr.Column(scale=7, min_width=340, elem_classes='rsa-stage-right'):
                        with gr.Column(elem_id='rsa-viewer', elem_classes='rsa-card'):
                            with gr.Tabs(elem_classes='rsa-view-tabs', overflow_behavior='wrap'):
                                with gr.Tab('Result', id='view-result'):
                                    overlay = gr.Image(label='Result', show_label=False, interactive=False,
                                                       height=468, buttons=out_btns, elem_id='rsa-overlay',
                                                       elem_classes='rsa-surface')
                                with gr.Tab("Bird's-eye", id='view-top'):
                                    topview = gr.Image(label="Bird's-eye view (arbitrary scale)", show_label=False,
                                                       interactive=False, height=468, buttons=out_btns,
                                                       elem_id='rsa-topview', elem_classes='rsa-surface')
                                with gr.Tab('Road area', id='view-road'):
                                    prev = gr.Image(label='Road area', show_label=False, interactive=False,
                                                    height=344, buttons=[], elem_id='rsa-preview',
                                                    elem_classes='rsa-surface')
                                    with gr.Row(equal_height=True, elem_classes='rsa-head-row'):
                                        gr.HTML(ui_c.help_text('<b>Yellow</b>: road area used for lanes; '
                                                               '<b>magenta</b>: vanishing point. In Manual mode, click '
                                                               'two opposite corners of a vehicle to add a box.'),
                                                scale=1, **raw)
                                        clear_btn = gr.Button('Clear boxes', size='sm', scale=0, min_width=0,
                                                              elem_classes='rsa-ghost')
                                    with gr.Accordion('Box table', open=False, elem_id='rsa-boxtable'):
                                        boxes_df = gr.Dataframe(headers=BOX_HEADERS, datatype='number',
                                                                column_count=4, value=boxes_frame([]),
                                                                interactive=True, max_height=160,
                                                                label='Boxes in px of the 1280×720 frame. Auto boxes '
                                                                      'land here: edit them, then switch to Manual '
                                                                      'to reuse them')

                        kpi = gr.HTML(kpi_ui(''), elem_id='rsa-kpis', **raw)

                # ---------------------------------------------------------------- insights, details
                with gr.Row(equal_height=True, elem_classes='rsa-eq'):
                    with gr.Column(scale=5, min_width=320, elem_id='rsa-insights', elem_classes='rsa-card'):
                        gr.HTML(ui_c.card_head('', 'Insights', 'What was found, which camera, and why',
                                               icon_name='spark'), **raw)
                        status = gr.HTML(elem_id='rsa-status', elem_classes='rsa-status')
                    with gr.Column(scale=7, min_width=340, elem_id='rsa-details', elem_classes='rsa-card'):
                        with gr.Tabs(elem_classes='rsa-detail-tabs', overflow_behavior='wrap'):
                            with gr.Tab('Boxes', id='d-boxes'):
                                box_out = gr.Dataframe(pd.DataFrame(columns=TABLE_COLS), interactive=False,
                                                       max_height=360, label='Boxes', show_label=False)
                                gr.HTML(ui_c.help_text('Click a row to explain it with Grad-CAM. Distances are '
                                                       'metres only for the calibrated TuSimple camera.'), **raw)
                            with gr.Tab('Explain', id='explain'):
                                explain_dd = gr.Dropdown(choices=[], value=None, label='Box to explain',
                                                         info='Grad-CAM of our object CNN for one classified box')
                                gc_img = gr.Image(label='Grad-CAM of our object CNN', show_label=False,
                                                  interactive=False, height=300, buttons=[], elem_id='rsa-gradcam',
                                                  elem_classes='rsa-surface')
                                gc_cap = gr.Markdown(elem_classes='rsa-note')
                            with gr.Tab('Signs', id='d-signs'):
                                sign_out = gr.Dataframe(pd.DataFrame(columns=['reference', 'status', 'matches',
                                                                              'inliers']),
                                                        interactive=False, max_height=360, label='Signs',
                                                        show_label=False)
                            with gr.Tab('Timings', id='d-timings'):
                                time_out = gr.Dataframe(pd.DataFrame(columns=['stage', 'ms']), interactive=False,
                                                        max_height=360, label='Timings', show_label=False)
                            with gr.Tab('Stages', id='d-stages'):
                                with gr.Row(elem_classes='rsa-chips'):
                                    show_stages = gr.Checkbox(False, label='Compute pipeline stages on Analyze '
                                                                           '(one extra lane pass)', min_width=0)
                                stage = dict(interactive=False, height=250, buttons=['fullscreen'],
                                             elem_classes=['rsa-surface', 'rsa-stage-img'])
                                with gr.Row():
                                    st_cand = gr.Image(label='1 · Candidate pixels (image frame)', **stage)
                                    st_top = gr.Image(label='2 · Top view, before the CNN filter', **stage)
                                with gr.Row():
                                    st_filt = gr.Image(label='3 · After the CNN patch filter', **stage)
                                    st_score = gr.Image(label='4 · Patch scores (blue 0, red 1, gray unscored)',
                                                        **stage)
                            with gr.Tab('Downloads', id='d-files'):
                                files_out = gr.File(label='Geometry JSON and predictions CSV', file_count='multiple')

                # ---------------------------------------------------------------- settings (collapsed)
                with gr.Accordion('Advanced settings', open=False, elem_id='rsa-settings', elem_classes='rsa-settings'):
                    with gr.Tabs(overflow_behavior='wrap'):
                        with gr.Tab('Road geometry'):
                            gr.HTML(ui_c.help_text(
                                'Lanes are searched inside the yellow trapezoid and mapped to the top view; its sides '
                                'pass through the vanishing point (magenta cross). The defaults are the TuSimple '
                                'camera. When they do not give both lanes, Analyze tries <b>Auto-estimate</b> once by '
                                'itself; you can also move the sliders until the sides follow the lane lines.'), **raw)
                            with gr.Row():
                                s_vpx = gr.Slider(-640, 1920, value=round(DEFAULT_PARAMS['vp_x'], 1), step=1,
                                                  label='Vanishing point x')
                                s_vpy = gr.Slider(-360, 700, value=round(DEFAULT_PARAMS['vp_y'], 1), step=1,
                                                  label='Horizon y (vanishing point y)')
                                s_top = gr.Slider(0, 715, value=round(DEFAULT_PARAMS['top_y'], 1), step=1,
                                                  label='Top row y')
                            with gr.Row():
                                s_bot = gr.Slider(100, 720, value=round(DEFAULT_PARAMS['bottom_y'], 1), step=1,
                                                  label='Bottom row y')
                                s_bcx = gr.Slider(-640, 1920, value=round(DEFAULT_PARAMS['bottom_cx'], 1), step=1,
                                                  label='Bottom center x')
                                s_bw = gr.Slider(100, 4000, value=round(DEFAULT_PARAMS['bottom_w'], 1), step=1,
                                                 label='Bottom width')
                            geo_note = gr.Markdown(geometry_note(DEFAULT_PARAMS),
                                                   elem_classes=['rsa-note', 'rsa-geo-note'])
                            with gr.Row(elem_classes='rsa-tools'):
                                auto_btn = gr.Button('Auto-estimate vanishing point', variant='secondary', size='sm')
                                reset_btn = gr.Button('Reset to TuSimple camera', size='sm', elem_classes='rsa-ghost')
                                save_btn = gr.Button('Save camera YAML', size='sm', elem_classes='rsa-ghost')
                            gr.HTML(ui_c.help_text('Save writes <code>configs/camera_custom.yaml</code>; reuse it for '
                                                   'this phone and mounting through the camera key of a config.'),
                                    **raw)
                            geo_msg = gr.HTML()
                        with gr.Tab('Detection'):
                            with gr.Row():
                                det_thr = gr.Slider(0.05, 0.95, value=0.4, step=0.05,
                                                    label='Detector proposal score threshold')
                                min_side = gr.Slider(8, 64, value=16, step=1, label='Detector min box short side (px)')
                                sw_thr = gr.Slider(0.3, 0.99, value=0.9, step=0.01,
                                                   label='Sliding window: min CNN score (non-background)')
                        with gr.Tab('Input & models'):
                            with gr.Row():
                                norm_mode = gr.Radio([('Center crop', 'crop'), ('Pad', 'pad')], value='crop',
                                                     label='Fit photo to 1280×720',
                                                     info='Crop avoids black bars that look like edges',
                                                     elem_classes='rsa-seg')
                                device = gr.Dropdown(['cpu', 'auto', 'mps'], value='cpu', label='Inference device',
                                                     info='cpu keeps the GPU free for training; the detector takes '
                                                          'a few s on cpu')
                            with gr.Row():
                                cfg_path = gr.Textbox(os.path.relpath(DEFAULT_CONFIG, ROOT), label='Pipeline config')
                                lane_w = gr.Textbox(lane_w0, label='Lane CNN weights')
                            with gr.Row():
                                obj_w = gr.Textbox(obj_w0, label='Object CNN weights')
                                refs_dir = gr.Textbox(refs0, label='Sign reference folder')

            with gr.Tab('Video', id='video', elem_id='rsa-tab-video'):
                with gr.Row(equal_height=True, elem_classes='rsa-stage'):
                    with gr.Column(scale=5, min_width=320, elem_id='rsa-vinput', elem_classes='rsa-card'):
                        gr.HTML(ui_c.card_head('01', 'Clip', 'Drop a dash-cam or phone clip (mp4, mov). Processing '
                                               'starts on upload.'), **raw)
                        v_in = gr.Video(sources=['upload'], include_audio=True, format=None, label='Video',
                                        show_label=False, height=250, elem_id='rsa-vdrop', elem_classes='rsa-drop')
                        v_examples = sample_videos()
                        v_ex = gr.Examples(examples=[[p] for p in v_examples], inputs=[v_in],
                                           example_labels=[video_example_label(p) for p in v_examples],
                                           label='Try a sample clip') if v_examples else None
                        v_rot = gr.Radio(rot_choices, value=0, label='Rotation', info='For sideways phone clips',
                                         elem_classes='rsa-seg')
                        with gr.Row(elem_classes='rsa-chips'):
                            v_signs = gr.Checkbox(True, label='Signs', min_width=0)
                            v_dist = gr.Checkbox(True, label='Distances', min_width=0)
                            v_gaps = gr.Checkbox(False, label='Gap to car ahead', min_width=0)
                        gr.HTML(ui_c.help_text('<b>Signs</b>: SIFT every few frames, untracked. <b>Distances</b>, '
                                               '<b>gaps</b> and <b>ego speed</b>: metres only for 1280×720 '
                                               'TuSimple-like footage. Collision warnings and the trip report are '
                                               'always on.'), **raw)
                        v_btn = gr.Button('Process video', variant='primary', size='lg', elem_id='rsa-vbtn',
                                          elem_classes='rsa-primary')
                        # shown only while a video is processing (body.rsa-busy-video, set by static/app.js)
                        v_stop = gr.Button('Stop processing', variant='stop', size='lg', elem_id='rsa-vstop',
                                           elem_classes='rsa-stop')
                        v_note = gr.Markdown(video_time_note(300), elem_classes=['rsa-note', 'rsa-eta'])
                        with gr.Accordion('Video settings', open=False, elem_id='rsa-vsettings',
                                          elem_classes='rsa-settings'):
                            v_every = gr.Slider(1, 20, value=int(settings.BASE_CFG['video']['propose_every']), step=1,
                                                label='Vehicle proposals every N frames (tracking fills the gaps)')
                            v_max = gr.Slider(20, 2000, value=300, step=10, label='Max frames to process')
                            v_prop = gr.Radio([('Detector', 'detector'), ('Sliding window', 'sliding')],
                                              value=settings.BASE_CFG['video']['proposer'], label='Proposer',
                                              info='Detector: COCO proposals, our CNN classifies. Sliding window: '
                                                   'our CNN only.', elem_classes='rsa-seg')
                            v_fit = gr.Radio(fit_choices, value='auto', label='Fit frames to 1280×720',
                                             info='Auto letterboxes clips that are not 16:9. Letterbox keeps the whole '
                                                  'frame (portrait clips); crop keeps the TuSimple scale for 16:9 '
                                                  'dash-cam footage.', elem_classes='rsa-seg')
                            v_sign_every = gr.Slider(1, 60, value=10, step=1, label='Sign search every K frames')
                    with gr.Column(scale=7, min_width=340, elem_classes='rsa-stage-right'):
                        with gr.Column(elem_id='rsa-vviewer', elem_classes='rsa-card'):
                            gr.HTML(ui_c.card_head('', 'Annotated clip', 'Lanes, tracked vehicles with our CNN class, '
                                                   'time-to-collision, lane-departure and collision banners, speed',
                                                   icon_name='frames'), **raw)
                            v_out = gr.Video(label='Annotated video', show_label=False, interactive=False,
                                             height=420, format=None, elem_id='rsa-vout', elem_classes='rsa-surface')
                        v_kpi = gr.HTML(video_kpi_ui(''), elem_id='rsa-vkpis', **raw)
                with gr.Row(equal_height=True, elem_classes='rsa-eq'):
                    with gr.Column(scale=5, min_width=320, elem_classes='rsa-card'):
                        gr.HTML(ui_c.card_head('', 'Insights', 'Camera, lane departures, collision warnings, '
                                               'speed, tracks and signs', icon_name='spark'), **raw)
                        v_status = gr.HTML(elem_id='rsa-vstatus', elem_classes='rsa-status')
                    with gr.Column(scale=7, min_width=340, elem_classes='rsa-card'):
                        with gr.Tabs(elem_classes='rsa-detail-tabs', overflow_behavior='wrap'):
                            with gr.Tab('Tracks'):
                                v_tracks = gr.Dataframe(pd.DataFrame(columns=['track_id', 'label', 'prob',
                                                                              'first_frame', 'last_frame', 'n_obs']),
                                                        interactive=False, max_height=300, label='Tracks',
                                                        show_label=False)
                            with gr.Tab('Report', id='v-report'):
                                v_report = gr.HTML(REPORT_IDLE, elem_id='rsa-vreport', elem_classes='rsa-report',
                                                   **raw)
                            with gr.Tab('Downloads'):
                                v_files = gr.File(label='Tracks CSV, frames CSV and trip report (HTML)',
                                                  file_count='multiple')

            if thermal_on:
                thermal_tab = build_thermal_tab(raw, out_btns)

        sliders = [s_vpx, s_vpy, s_top, s_bot, s_bcx, s_bw]
        toggles = [t_lanes, t_objects, t_signs, t_cnn, show_stages]
        run_settings = [cfg_path, lane_w, obj_w, refs_dir, device]
        auto = [box_mode, hide_bg, det_thr, sw_thr, min_side]
        stage_panels = [st_cand, st_top, st_filt, st_score]
        results = [overlay, topview, status, box_out, sign_out, time_out, files_out, *stage_panels,
                   boxes_df, prev, cam_state, explain_dd, gc_img, gc_cap, explain_state]
        analyze_inputs = [img_state, src_state, boxes_df, *toggles, *run_settings, *auto, *sliders]

        image_runs = []   # every event that runs an analysis: the Stop button cancels whichever is running

        def with_kpis(dep):
            """Refresh the KPI cards from the outputs the analysis just produced (no recomputation)."""
            image_runs.append(dep)
            return dep.then(kpi_ui, [status, box_out, sign_out, time_out], kpi, show_progress='hidden')

        # One drop = full result: the upload handler normalizes, then Analyze runs on its own.
        load_outs = [img_state, click_state, boxes_df, prev, status, src_state]
        load_ins = [upload, norm_mode, rot_state, *sliders]
        # A new photo starts unrotated; the rotate buttons turn it and re-run everything.
        with_kpis(upload.upload(lambda: 0, None, rot_state).then(on_upload, load_ins, load_outs).then(
            analyze_ui_g, [t_gaps, *analyze_inputs], results))
        with_kpis(norm_mode.change(on_upload, load_ins, load_outs).then(
            analyze_ui_g, [t_gaps, *analyze_inputs], results))
        with_kpis(rot_l.click(lambda r: (r - 90) % 360, rot_state, rot_state).then(
            on_upload, load_ins, load_outs).then(analyze_ui_g, [t_gaps, *analyze_inputs], results))
        with_kpis(rot_r.click(lambda r: (r + 90) % 360, rot_state, rot_state).then(
            on_upload, load_ins, load_outs).then(analyze_ui_g, [t_gaps, *analyze_inputs], results))
        for s in sliders:
            s.change(on_redraw, [img_state, click_state, boxes_df, *sliders], [prev, geo_note], show_progress='hidden')
        boxes_df.input(on_redraw, [img_state, click_state, boxes_df, *sliders], [prev, geo_note], show_progress='hidden')
        prev.select(on_click, [img_state, click_state, boxes_df, *sliders], [click_state, boxes_df, prev, box_mode])
        clear_btn.click(on_clear_boxes, [img_state, *sliders], [click_state, boxes_df, prev])
        auto_btn.click(on_auto, [img_state, *sliders], [*sliders, geo_msg])
        reset_btn.click(on_reset_camera, None, sliders)
        save_btn.click(on_save_camera, sliders, geo_msg)
        with_kpis(run_btn.click(analyze_ui_g, [t_gaps, *analyze_inputs], results))
        with_kpis(t_gaps.input(analyze_ui_g, [t_gaps, *analyze_inputs], results))
        # Changing what is shown re-runs Analyze (detector proposals are cached per image, so cheap).
        with_kpis(box_mode.input(analyze_ui_g, [t_gaps, *analyze_inputs], results))
        show_stages.input(on_stages, [img_state, show_stages, cam_state, cfg_path, lane_w, obj_w, device, *sliders],
                          stage_panels)

        if ex is not None:
            # Wire the example click ourselves so the handler also receives the toggles and settings.
            with_kpis(ex.load_input_event.then(lambda: 0, None, rot_state).then(
                load_example_g, [t_gaps, upload, norm_mode, *toggles, *run_settings, *auto, *sliders],
                [img_state, click_state, src_state, *results]))

        # Stop: Gradio cancels this browser session's running analysis at once and leaves every output as it was
        # (the previous result stays). The step already running finishes quietly in the background.
        stop_btn.click(on_analysis_stopped, None, None, cancels=image_runs, show_progress='hidden')

        # Grad-CAM: a click on a result row or a pick in the dropdown explains that box.
        box_out.select(on_box_select, [img_state, explain_state, obj_w], [explain_dd, gc_img, gc_cap])
        explain_dd.input(on_explain, [img_state, explain_state, explain_dd, obj_w], [gc_img, gc_cap])

        # Video: upload or button runs everything; settings only update the time note.
        v_ins = [v_in, v_every, v_max, v_prop, v_rot, v_fit, v_signs, v_sign_every, v_dist,
                 cfg_path, lane_w, obj_w, refs_dir]
        v_outs = [v_out, v_files, v_status, v_tracks, v_report]   # on_video's four outputs + the report preview

        def with_video_kpis(dep):
            return dep.then(video_kpi_ui, [v_status, v_tracks], v_kpi, show_progress='hidden')
        with_video_kpis(v_in.upload(on_video_g, [v_gaps, *v_ins], v_outs))
        if v_ex is not None:
            with_video_kpis(v_ex.load_input_event.then(on_video_g, [v_gaps, *v_ins], v_outs))
        with_video_kpis(v_btn.click(on_video_g, [v_gaps, *v_ins], v_outs))
        # Stop: outside the queue so it runs at once while on_video_g is busy; the run ends after the current frame
        # and still returns the frames processed so far (rsa.video.run_video should_stop).
        v_stop.click(on_video_stop, None, None, queue=False, show_progress='hidden')
        for c in (v_max, v_signs, v_sign_every):
            c.change(video_time_note, [v_max, v_signs, v_sign_every], v_note, show_progress='hidden')
        if thermal_on:
            wire_thermal_tab(demo, thermal_tab)
    return demo


def build_thermal_tab(raw, out_btns) -> dict:
    """The Thermal mode tab (inside build_ui's mode Tabs): the requirements card and the model status card, then
    the same stage / KPI / insights / detail layout as the Image tab. Returns its components by name."""
    info0 = thermal_model_info()
    card0, details0 = thermal_cards(info0)
    samples = thermal_samples()
    c = {}
    with gr.Tab('Thermal', id='thermal', elem_id='rsa-tab-thermal'):
        with gr.Column(elem_id='rsa-tintro', elem_classes='rsa-card'):
            gr.HTML(ui_c.thermal_requirements_html(), **raw)
            c['card'] = gr.HTML(card0, elem_id='rsa-tmodel', **raw)
        with gr.Row(equal_height=True, elem_classes='rsa-stage'):
            with gr.Column(scale=5, min_width=320, elem_id='rsa-tinput', elem_classes='rsa-card'):
                gr.HTML(ui_c.card_head('01', 'Thermal frame', 'Drop an 8-bit thermal frame (white-hot gray). '
                                       'Analysis starts at once.'), **raw)
                c['in'] = gr.Image(type='filepath', image_mode=None, sources=['upload', 'clipboard'],
                                   label='Thermal frame', show_label=False, height=250, elem_id='rsa-tdrop',
                                   elem_classes='rsa-drop',
                                   placeholder='# Drop a thermal frame here\nor click to browse (8-bit gray, e.g. '
                                               'FLIR 640×512)')
                c['ex'] = gr.Examples(examples=[[p] for p in samples], inputs=[c['in']],
                                      label='FLIR ADAS v2 test frames') if samples else None
                c['mode'] = gr.Radio(THERMAL_BOX_MODES, value='detector', label='Boxes',
                                     info='The COCO detector proposes people, bicycles and cars; our thermal CNN '
                                          'names every box. Manual: type boxes in the table below.',
                                     elem_classes='rsa-seg')
                with gr.Accordion('Manual boxes', open=False, elem_id='rsa-tboxes'):
                    c['manual'] = gr.Dataframe(headers=BOX_HEADERS, datatype='number', column_count=4,
                                               value=boxes_frame([]), interactive=True, max_height=160,
                                               label='Boxes in px of the thermal frame. Detector boxes land here: edit '
                                                     'them, then switch to Manual')
                c['btn'] = gr.Button('Analyze thermal frame', variant='primary', size='lg', elem_id='rsa-tanalyze',
                                     elem_classes='rsa-primary')
                # shown only while a thermal frame is analysed (body.rsa-busy-thermal, set by static/app.js)
                c['stop'] = gr.Button('Stop analysis', variant='stop', size='lg', elem_id='rsa-tstop',
                                      elem_classes='rsa-stop')
            with gr.Column(scale=7, min_width=340, elem_classes='rsa-stage-right'):
                with gr.Column(elem_id='rsa-tviewer', elem_classes='rsa-card'):
                    with gr.Tabs(elem_classes='rsa-view-tabs', overflow_behavior='wrap'):
                        with gr.Tab('Result', id='t-view-result'):
                            c['overlay'] = gr.Image(label='Thermal result', show_label=False, interactive=False,
                                                    height=468, buttons=out_btns, elem_id='rsa-toverlay',
                                                    elem_classes='rsa-surface')
                        with gr.Tab('Original thermal', id='t-view-orig'):
                            c['orig'] = gr.Image(label='Original thermal frame', show_label=False, interactive=False,
                                                 height=468, buttons=out_btns, elem_id='rsa-torig',
                                                 elem_classes='rsa-surface')
                    # display-only controls next to the picture: the model always sees the gray frame
                    with gr.Row(equal_height=True, elem_classes='rsa-ttools'):
                        cmap0 = THERMAL_CFG['colormap'] if THERMAL_CFG['colormap'] in dict(THERMAL_COLORMAPS).values() \
                            else 'inferno'
                        c['cmap'] = gr.Radio(THERMAL_COLORMAPS, value=cmap0, label='Colour map', show_label=False,
                                             container=False, scale=3, min_width=280, elem_id='rsa-tcmap',
                                             elem_classes='rsa-seg')
                        # Background boxes are never drawn (no toggle since 2026-12-23); the table keeps them.
                        c['hide_bg'] = gr.State(True)
                    gr.HTML(ui_c.thermal_legend_html(), **raw)
                c['kpi'] = gr.HTML(thermal_kpi_ui(''), elem_id='rsa-tkpis', **raw)
        with gr.Row(equal_height=True, elem_classes='rsa-eq'):
            with gr.Column(scale=5, min_width=320, elem_id='rsa-tinsights', elem_classes='rsa-card'):
                gr.HTML(ui_c.card_head('', 'Insights', 'Model, input check and what was found', icon_name='spark'),
                        **raw)
                c['status'] = gr.HTML(elem_id='rsa-tstatus', elem_classes='rsa-status')
            with gr.Column(scale=7, min_width=340, elem_id='rsa-tdetails', elem_classes='rsa-card'):
                with gr.Tabs(elem_classes='rsa-detail-tabs', overflow_behavior='wrap'):
                    with gr.Tab('Boxes', id='t-boxes'):
                        c['table'] = gr.Dataframe(pd.DataFrame(columns=thermal_mod.THERMAL_COLS), interactive=False,
                                                  max_height=360, label='Boxes', show_label=False)
                        gr.HTML(ui_c.help_text('<b>predicted_class</b> and <b>score</b> are our thermal CNN\'s; '
                                               '<b>proposal_label</b> is only what the COCO detector proposed. Boxes '
                                               'are in px of the thermal frame.'), **raw)
                    with gr.Tab('Model', id='t-model'):
                        c['model'] = gr.HTML(details0, elem_id='rsa-tmodelinfo', **raw)
                    with gr.Tab('Timings', id='t-timings'):
                        c['time'] = gr.Dataframe(pd.DataFrame(columns=THERMAL_TIME_COLS), interactive=False,
                                                 max_height=360, label='Timings', show_label=False)
                    with gr.Tab('Downloads', id='t-files'):
                        c['files'] = gr.File(label='Overlay PNG and boxes CSV', file_count='multiple')
    return c


def on_analysis_stopped():
    """Stop button of the Image and Thermal tabs (the cancel itself is done by Gradio: cancels=[...])."""
    gr.Info('Analysis stopped. The previous result is kept.')


def wire_thermal_tab(demo, c) -> None:
    """Events of the Thermal tab: a drop, an example, the button and each display control run on_thermal (the
    detector proposals are cached per frame, so the controls are cheap), then the KPI cards are refreshed from its
    outputs; a page load refreshes the model cards. Nothing here touches the Image or Video tab components."""
    ins = [c['in'], c['mode'], c['cmap'], c['hide_bg'], c['manual']]
    outs = [c['overlay'], c['orig'], c['status'], c['table'], c['time'], c['files'], c['manual'], c['card'],
            c['model']]

    thermal_runs = []   # every event that runs on_thermal: the Stop button cancels whichever is running

    def with_kpis(dep):
        thermal_runs.append(dep)
        return dep.then(thermal_kpi_ui, [c['status'], c['table'], c['time']], c['kpi'], show_progress='hidden')
    with_kpis(c['in'].upload(on_thermal, ins, outs))
    with_kpis(c['btn'].click(on_thermal, ins, outs))
    for ctl in (c['mode'], c['cmap']):
        with_kpis(ctl.input(on_thermal, ins, outs))
    if c.get('ex') is not None:
        with_kpis(c['ex'].load_input_event.then(on_thermal, ins, outs))
    c['stop'].click(on_analysis_stopped, None, None, cancels=thermal_runs, show_progress='hidden')
    demo.load(thermal_model_ui, None, [c['card'], c['model']], show_progress='hidden')
