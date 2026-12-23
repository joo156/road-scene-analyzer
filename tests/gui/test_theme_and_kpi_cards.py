"""Tests for the GUI look-and-feel layer (rsa/gui: theme.py, components.py, kpi.py, static/): status cards, KPI summary cards, assets and wiring.

The KPI cards are derived only from outputs the handlers already return (status HTML and tables), so
these tests feed them the exact strings and tables the GUI handlers produce.
"""
import re
import warnings

import numpy as np
import pandas as pd
import pytest

from rsa.gui import theme
from rsa.gui import components, kpi


def B(kind, text):
    return components.badge_html(kind, text)


# ---------------------------------------------------------------- status cards

def test_badge_keeps_text_class_and_kind():
    text = 'Gaps: "gap N m" = bumper-to-bumper distance; n/a (uncalibrated camera).'
    h = B('info', text)
    assert 'class="rsa-badge"' in h and 'data-kind="info"' in h
    assert 'Gaps:' in h and 'n/a (uncalibrated camera)' in h       # substrings the handler tests look for
    assert h.count('<b>') == 1 and '<b>Gaps:</b>' in h
    assert re.sub(r'<[^>]+>', '', h).strip() == text                 # nothing added or lost but markup


@pytest.mark.parametrize('text, lead', [
    ('Lanes: both ego-lane boundaries found (classical candidates).', 'Lanes:'),
    ('Objects (auto, sliding window): no vehicle proposals above the threshold.', 'Objects (auto, sliding window):'),
    ('Lane departure: 0 warning episode(s), 0 frame(s) with the banner.', 'Lane departure:'),
    ('Lane CNN weights not found (/x/y/lane.pt): the CNN filter uses the dummy.', None),
    ('Loaded 1600x1200, center-cropped to 1280x720. Analyzing automatically...', None),
])
def test_badge_bold_lead_in_only_for_short_topics(text, lead):
    h = B('ok', text)
    assert (f'<b>{lead}</b>' in h) if lead else ('<b>' not in h)


def test_badge_unknown_kind_falls_back_to_info():
    assert 'data-kind="info"' in B('nope', 'x')


def test_badges_round_trip():
    html_ = B('ok', 'Lanes: a &amp; b') + '\n' + B('warn', 'Signs: none') + '<div class="rsa-time">Total 5 ms</div>'
    assert kpi.badges(html_) == [('ok', 'Lanes: a & b'), ('warn', 'Signs: none')]
    assert kpi.badges('') == [] and kpi.badges(None) == []


# ---------------------------------------------------------------- image KPIs

def _status(*badges, total_ms=1234):
    return '\n'.join(badges + (f'<div class="rsa-time">Total {total_ms} ms (pipeline 90 ms; details in the Timings tab)</div>',))


BOXES = pd.DataFrame({'x': [1, 2, 3, 4], 'predicted_class': ['car', 'car', 'truck', 'background'],
                      'status': ['processed', 'processed', 'processed', 'rejected: background']})
SIGNS = pd.DataFrame({'reference': ['speed_limit_25', 'wrong_way'], 'status': ['matched', 'no_match'],
                      'matches': [30, 2], 'inliers': [12, 0]})
TIMES = pd.DataFrame({'stage': ['lanes', 'total', 'gui.total (everything above)'], 'ms': [40.0, 90.0, 14650.0]})


def test_image_kpis_idle_without_result():
    for status in ('', None, B('warn', 'Upload a road photo or click one of the examples first.')):
        cards = kpi.image_kpis(status, None, None, None)
        assert [c['key'] for c in cards] == ['lanes', 'vehicles', 'signs', 'time']
        assert all(c['tone'] == 'idle' and c['value'] == '—' for c in cards)


def test_image_kpis_from_result():
    status = _status(B('ok', 'Lanes: both ego-lane boundaries found (CNN-filtered candidates; camera: auto-estimated '
                             'vanishing point (614, 546), used because the slider trapezoid did not give both).'),
                     B('ok', 'Objects: 4 proposals from the pretrained COCO detector; class from OUR CNN: 2 car, 1 truck.'),
                     B('ok', 'Signs: searched 2 reference signs (speed_limit_25, wrong_way) over the whole image with '
                             'SIFT; 1 matched (speed_limit_25).'))
    lanes, veh, signs, time_ = kpi.image_kpis(status, BOXES, SIGNS, TIMES)
    assert (lanes['value'], lanes['unit'], lanes['tone']) == ('2', '/2', 'ok')
    assert 'CNN filter' in lanes['sub'] and 'auto camera' in lanes['sub']
    assert (veh['value'], veh['tone']) == ('3', 'ok') and veh['sub'] == '2 cars · 1 truck · 1 rejected'
    assert (signs['value'], signs['sub'], signs['tone']) == ('1', 'speed limit 25', 'ok')
    assert (time_['value'], time_['unit'], time_['sub']) == ('14.7', 's', 'Pipeline 90 ms')


def test_image_kpis_partial_and_switched_off():
    status = _status(B('warn', 'Lanes: insufficient evidence. Only the left boundary was found. (camera: x.)'),
                     B('info', 'Objects: switched off.'), B('info', 'Signs: switched off.'), total_ms=780)
    lanes, veh, signs, time_ = kpi.image_kpis(status, None, None, None)
    assert (lanes['value'], lanes['tone']) == ('1', 'warn') and 'left' in lanes['sub']
    assert veh['value'] == 'Off' and signs['value'] == 'Off'
    assert (time_['value'], time_['unit']) == ('780', 'ms')        # from the status line when no table
    none = kpi.image_kpis(_status(B('warn', 'Lanes: insufficient evidence. No boundary was found.'),
                                  B('info', 'Lanes: x'), B('warn', 'Signs: no reference images in refs.')))
    assert none[0]['value'] == '0' and none[2]['tone'] == 'warn'
    hidden = kpi.image_kpis(_status(B('info', 'Lanes: hidden (Lanes switched off).')))
    assert hidden[0]['value'] == 'Off'


def test_image_kpis_manual_without_boxes():
    status = _status(B('ok', 'Lanes: both ego-lane boundaries found (classical candidates; camera: slider trapezoid).'),
                     B('info', 'Objects (manual): no boxes yet. Click two opposite corners of a vehicle.'))
    veh = kpi.image_kpis(status, pd.DataFrame(columns=['x', 'predicted_class', 'status']))[1]
    assert veh['value'] == '0' and 'no boxes yet' in veh['sub']


# ---------------------------------------------------------------- video KPIs

VIDEO_LINES = [
    ('ok', 'Processed 32 frames (1280x720, center-cropped to 1280x720) at 115 ms per frame (median 98); total 4.1 s.'),
    ('info', 'Camera: TuSimple camera (camera_tusimple.yaml).'),
    ('warn', 'Lane departure: 2 warning episode(s), 9 frame(s) with the banner (threshold 0.50 m).'),
    ('info', 'Tracks: 19 in total, 10 seen at least twice (proposals every 5 frames by the detector).')]
VIDEO_STATUS = '\n'.join(B(k, t) for k, t in VIDEO_LINES)


def test_video_kpis_from_summary():
    tracks = pd.DataFrame({'track_id': [1, 2, 3], 'label': ['car', 'bus', 'background (not a vehicle)']})
    frames, speed, tr, ldw = kpi.video_kpis(VIDEO_STATUS, tracks)
    assert (frames['value'], frames['sub']) == ('32', '1280x720 · center-cropped')
    assert (speed['value'], speed['unit'], speed['sub']) == ('115', 'ms', 'Median 98 ms')
    assert (tr['value'], tr['sub']) == ('10', '19 in total · 2 vehicles')
    assert (ldw['value'], ldw['tone']) == ('2', 'warn')


def test_video_kpis_idle_on_failure_and_ldw_off():
    assert all(c['tone'] == 'idle' for c in kpi.video_kpis(B('bad', 'Video processing failed: ValueError: x')))
    lines = list(VIDEO_LINES)
    lines[2] = ('info', 'Lane departure: switched off for this clip, because no camera gave both lane boundaries.')
    assert kpi.video_kpis('\n'.join(B(k, t) for k, t in lines))[3]['value'] == 'Off'


# ---------------------------------------------------------------- rendering

def test_kpi_html_count_up_markup_and_escaping():
    cards = [kpi.card('a', 'A', '14.7', 's', 'x < y', 'accent'), kpi.card('b', 'B', 'Off', tone='off'),
             kpi.card('c', 'C', '3', tone='ok')]
    h = kpi.kpi_html(cards)
    assert 'data-count="14.7" data-decimals="1"' in h and 'data-count="3" data-decimals="0"' in h
    assert h.count('data-count') == 2                     # 'Off' is not animated
    assert 'x &lt; y' in h and 'data-state="done"' in h
    assert 'data-state="idle"' in kpi.kpi_html(kpi.IDLE_IMAGE)


# ---------------------------------------------------------------- assets

def test_assets_make_no_network_requests():
    for text in (theme.css(), theme.js(), theme.head()):
        urls = re.findall(r'(?:https?:)?//[\w.-]+\.[a-z]{2,}[^\s"\')]*', text)
        assert all('www.w3.org/2000/svg' in u for u in urls), urls      # only the SVG namespace
        assert '@import' not in text and 'googleapis' not in text


def test_at_rules_live_in_head_not_in_css():
    """Gradio keeps media blocks of launch(css=...) only container-scoped and drops @property / @supports."""
    assert not re.search(r'@media|@supports|@property', theme.css())
    head = theme.head()
    assert '<style' in head and '@property --rsa-angle' in head and 'prefers-reduced-motion' in head


def test_js_is_a_guarded_arrow_function():
    js = theme.js()
    assert js.startswith('() =>') and js.endswith('}') and 'try' in js and 'catch' in js


def _css_rules():
    css = re.sub(r'/\*.*?\*/', '', theme.css(), flags=re.S)
    return [(sel.strip(), body) for sel, body in re.findall(r'([^{}]+)\{([^{}]*)\}', css)]


def test_idle_page_runs_no_endless_animation():
    """A page nobody touches must not paint every frame: each endless animation is paused at rest or tied to
    a state (pointer on the zone, a dragged file, an analysis in progress)."""
    states = ('rsa-busy', 'status-tracker', ':hover', ':focus-visible', 'rsa-drag', 'data-state=busy', 'generating')
    endless = [(sel, body) for sel, body in _css_rules() if 'infinite' in body]
    assert endless
    for sel, body in endless:
        assert ('animation-play-state: paused' in body
                or all(any(s in part for s in states) for part in sel.split(','))), sel
    aurora = [body for sel, body in _css_rules() if sel == 'body::before']
    assert aurora and 'animation' not in aurora[0] and 'will-change' not in aurora[0]


def test_backdrop_blur_only_on_small_surfaces():
    """Large or many surfaces (cards, KPIs, settings, progress overlays, buttons) are tinted, not blurred."""
    small = ('.rsa-chip', '.icon-button-wrapper', '.empty::after', '.toast')
    blurred = [sel for sel, body in _css_rules() if 'backdrop-filter' in body]
    assert blurred and all(any(s in sel for s in small) for sel in blurred), blurred


def test_motion_layer_is_cheap_at_rest():
    js, head = theme.js(), theme.head()
    assert 'visibilitychange' in js and 'pointerover' in js            # paused when hidden, spotlight on cards only
    assert 'attributeFilter' in js and 'status-tracker' in js
    assert '@property --mx' in head and '@property --my' in head          # not inherited: one card restyled


# ---------------------------------------------------------------- app integration

gr = pytest.importorskip('gradio')
warnings.filterwarnings('ignore')
from rsa.gui import helpers as gh  # noqa: E402
from rsa.gui import image_tab, layout, settings  # noqa: E402

VALS = [settings.DEFAULT_PARAMS[k] for k in gh.PARAM_KEYS]
DUMMY = ['configs/demo.yaml', 'runs/__missing__/lane.pt', 'runs/__missing__/obj.pt', 'annotations/ref_signs/demo', 'cpu']


def test_theme_uses_local_fonts_only():
    fonts = list(layout.THEME._font) + list(layout.THEME._font_mono)
    assert all(isinstance(f, str) or type(f).__name__ != 'GoogleFont' for f in fonts)
    assert not any(type(f).__name__ == 'GoogleFont' for f in fonts)


def test_kpi_ui_on_real_analyze_outputs():
    img = np.full((720, 1280, 3), 120, np.uint8)
    out = image_tab.analyze_ui(img, (1280, 720), image_tab.boxes_frame([(100, 400, 80, 60)]), True, True, True, True, False,
                         *DUMMY, 'manual', True, 0.4, 0.9, 16, *VALS)
    h = image_tab.kpi_ui(out[2], out[3], out[4], out[5])
    assert 'data-state="done"' in h and h.count('class="rsa-kpi"') == 4
    lanes, veh, signs, time_ = kpi.image_kpis(out[2], out[3], out[4], out[5])
    assert veh['value'] == '1' and time_['unit'] in ('ms', 's') and signs['value'] in ('0', '1', '2')
    assert 'data-state="idle"' in image_tab.kpi_ui(*image_tab.analyze_ui(None, None, None, True, True, True, True, False, *DUMMY,
                                                            'manual', True, 0.4, 0.9, 16, *VALS)[2:6])


def test_kpi_cards_refresh_after_every_analysis():
    """Each analysis (analyze_ui_g, or load_example_g when the example gallery exists) is followed by exactly one
    kpi_ui step; handler wiring itself is unchanged. The gallery exists only when sample photos are present."""
    demo = layout.build_ui()
    names = [getattr(bf.fn, '__name__', '') for bf in demo.fns.values()]
    assert names.count('analyze_ui_g') >= 6
    assert names.count('kpi_ui') == names.count('analyze_ui_g') + names.count('load_example_g')
    assert names.count('video_kpi_ui') == names.count('on_video_g') >= 2
    for bf in demo.fns.values():
        if getattr(bf.fn, '__name__', '') == 'analyze_ui_g':
            assert len(bf.inputs) == 25 and len(bf.outputs) == 18


def test_placeholder_is_dark_and_sized():
    p = image_tab.placeholder('No patch was scored\n(12 candidate px)', (320, 180))
    assert p.shape == (180, 320, 3) and p.dtype == np.uint8
    assert tuple(p[2, 2]) == image_tab.PLACEHOLDER_BG and p.max() > 150          # text drawn on the dark panel


def test_image_kpis_uncalibrated_lane_warning_uses_real_app_text():
    """The lane badge for a fit made with an uncalibrated camera (image_tab.uncalibrated_lane_text) must map to a
    2/2 warning card, not to 'Lane step failed'. Built with the app's own text function so the two cannot drift."""
    from types import SimpleNamespace
    pytest.importorskip('gradio')
    from rsa.gui import image_tab
    lanes_xy = {'left': (0.0, 140.0), 'right': (0.0, 500.0)}
    weak = SimpleNamespace(lanes=lanes_xy, info={'lane_info': {'fit': {'left': {'ratio': 0.41}, 'right': {'ratio': 0.42}}}})
    good = SimpleNamespace(lanes=lanes_xy, info={'lane_info': {'fit': {'left': {'ratio': 0.68}, 'right': {'ratio': 0.74}}}})
    cam_txt = ('camera: auto-estimated vanishing point (614, 546), used because the slider trapezoid did not give '
               'both boundaries')
    for fr, want in ((weak, 'Weak support'), (good, 'check visually')):
        text = image_tab.uncalibrated_lane_text(fr, 'classical candidates', cam_txt, 546.0)
        lanes = kpi.image_kpis(_status(B('warn', text)))[0]
        assert (lanes['value'], lanes['unit'], lanes['tone']) == ('2', '/2', 'warn'), (text, lanes)
        assert want in lanes['sub'] and 'auto camera' in lanes['sub']


def test_stop_buttons_cancel_every_analysis_of_their_tab():
    """The Image and Thermal Stop buttons cancel (per browser session, done by Gradio) every event that runs an
    analysis in their own tab, and nothing in another tab; the Video Stop works cooperatively (run_video should_stop)."""
    from rsa.gui import layout
    demo = layout.build_ui()
    fns = list(demo.fns.values())
    name = lambda bf: getattr(bf.fn, '__name__', '') if bf.fn is not None else ''
    by_index = {bf._id if hasattr(bf, '_id') else i: bf for i, bf in enumerate(fns)}
    cancel_sets = [set(bf.cancels or []) for bf in fns if getattr(bf, 'cancels', None)]
    image_ids = {i for i, bf in by_index.items() if name(bf) in ('analyze_ui_g', 'load_example_g')}
    thermal_ids = {i for i, bf in by_index.items() if name(bf) == 'on_thermal'}
    assert image_ids and thermal_ids
    assert image_ids in cancel_sets, 'Image Stop must cancel every image analysis'
    assert thermal_ids in cancel_sets, 'Thermal Stop must cancel every thermal analysis'
    assert sum(1 for bf in fns if name(bf) == 'on_analysis_stopped') == 2
    import os   # the stop buttons are hidden unless their tab is busy; styled in head.css (not rewritten by Gradio)
    head_css = open(os.path.join(os.path.dirname(layout.__file__), 'static', 'head.css')).read()
    assert '#rsa-vstop, #rsa-istop, #rsa-tstop { display: none !important; }' in head_css
    for b, busy in (('#rsa-istop', 'rsa-busy-image'), ('#rsa-tstop', 'rsa-busy-thermal'), ('#rsa-vstop', 'rsa-busy-video')):
        assert f'body.{busy} {b}' in head_css
