"""KPI summary cards (lanes, vehicles, signs, time; video: frames, ms per frame, tracks, lane departure, and the
safety row: collision warnings, lowest time-to-collision, ego speed, trip-report events).

Derived ONLY from outputs the analysis handlers already return: the status HTML (rsa-badge cards), the
result box table, the sign table and the timings table (video: the status HTML and the track table).
Nothing is recomputed, so the cards can never disagree with the tables. Pure functions without gradio.
"""
from __future__ import annotations

import html as _html
import re

import pandas as pd

from .components import icon

_BADGE = re.compile(r'class="rsa-badge"[^>]*?data-kind="(\w+)".*?<span class="rsa-badge-text">(.*?)</span></div>',
                    re.S)
_TAG = re.compile(r'<[^>]+>')


def badges(status_html) -> list[tuple[str, str]]:
    """[(kind, plain text)] of every status card in the HTML, in order."""
    if not status_html:
        return []
    out = []
    for kind, body in _BADGE.findall(str(status_html)):
        text = _html.unescape(_TAG.sub('', body))
        out.append((kind, ' '.join(text.split())))
    return out


def _find(bs, prefix):
    return next(((k, t) for k, t in bs if t.startswith(prefix)), (None, None))


def _frame(df):
    """The tables come back from the browser as DataFrames (or None / dict before the first run)."""
    if df is None:
        return None
    if isinstance(df, dict) and 'data' in df:
        df = pd.DataFrame(df['data'], columns=df.get('headers'))
    try:
        df = pd.DataFrame(df)
    except Exception:
        return None
    return df if len(df.columns) else None


def card(key, label, value='—', unit='', sub='', tone='idle', icon_name='spark'):
    return {'key': key, 'label': label, 'value': value, 'unit': unit, 'sub': sub, 'tone': tone, 'icon': icon_name}


IDLE_IMAGE = [card('lanes', 'Lanes', sub='Ego-lane boundaries', icon_name='lanes'),
              card('vehicles', 'Vehicles', sub='Classified by our CNN', icon_name='car'),
              card('signs', 'Signs', sub='Matched with SIFT', icon_name='sign'),
              card('time', 'Time', sub='End to end', icon_name='clock')]

IDLE_VIDEO = [card('frames', 'Frames', sub='Annotated frames', icon_name='frames'),
              card('speed', 'Runtime', sub='Per frame', icon_name='gauge'),
              card('tracks', 'Tracks', sub='Vehicles followed', icon_name='tracks'),
              card('ldw', 'Departure', sub='Lane-departure episodes', icon_name='alert')]
# Labels stay <= 9 characters: longer ones are cut with an ellipsis at the 4-column desktop width.
# Second row (video safety features): shown when on_video's status has their cards (video_tab.video_safety_lines and the
# trip report line); a status without them keeps the original four cards.
IDLE_SAFETY = [card('fcw', 'Collision', sub='Warning episodes', icon_name='impact'),
               card('ttc', 'Min TTC', sub='Time to collision, in path', icon_name='timer'),
               card('egospeed', 'Ego speed', sub='Mean, road-plane flow', icon_name='speedo'),
               card('report', 'Events', sub='Trip safety report', icon_name='report')]


def _lanes(bs):
    kind, t = _find(bs, 'Lanes')
    c = dict(IDLE_IMAGE[0])
    if t is None:
        return c
    if 'switched off' in t or t.startswith('Lanes: hidden'):
        return dict(c, value='Off', sub='Lanes switched off', tone='off')
    cam = ' · auto camera' if 'auto-estimated vanishing point' in t and 'used because' in t else ''
    if 'both ego-lane boundaries found' in t:
        how = 'CNN filter' if 'CNN-filtered' in t else 'classical'
        return dict(c, value='2', unit='/2', sub=f'Both found · {how}{cam}', tone='ok')
    if 'both boundaries fitted, but with an uncalibrated camera' in t:
        # app.uncalibrated_lane_text: another camera than the calibrated TuSimple one, so never shown as confident.
        sub = 'Weak support · likely wrong' if 'Weak support' in t else 'Uncalibrated camera · check visually'
        return dict(c, value='2', unit='/2', sub=sub + cam, tone='warn')
    m = re.search(r'Only the (\w+) boundary', t)
    if m:
        return dict(c, value='1', unit='/2', sub=f'Only the {m.group(1)} boundary', tone='warn')
    if 'No boundary was found' in t:
        return dict(c, value='0', unit='/2', sub='No boundary found', tone='warn')
    return dict(c, value='!', sub='Lane step failed', tone='bad')


def _plural(word, n):
    if n == 1:
        return word
    return {'bus': 'buses'}.get(word, word if word.endswith('s') else word + 's')


def _vehicles(bs, box_table):
    kind, t = _find(bs, 'Objects')
    c = dict(IDLE_IMAGE[1])
    if t is None:
        return c
    if 'switched off' in t:
        return dict(c, value='Off', sub='Objects switched off', tone='off')
    df = _frame(box_table)
    if df is None or not {'status', 'predicted_class'} <= set(df.columns) or not len(df):
        sub = 'Manual mode: no boxes yet' if 'no boxes yet' in t else 'No vehicle found'
        return dict(c, value='0', sub=sub, tone='neutral')
    status = df['status'].astype(str)
    cls = df['predicted_class'].astype(str)
    veh = cls[(status == 'processed') & (cls != 'background')]
    n_bg = int(status.str.startswith('rejected').sum())
    counts = veh.value_counts()
    parts = [f'{v} {_plural(k, v)}' for k, v in counts.items()]
    if n_bg:
        parts.append(f'{n_bg} rejected')
    return dict(c, value=str(len(veh)), sub=' · '.join(parts) or 'No vehicle found',
                tone='ok' if len(veh) else 'neutral')


def _signs(bs, sign_table):
    kind, t = _find(bs, 'Signs')
    c = dict(IDLE_IMAGE[2])
    if t is None:
        return c
    if 'switched off' in t:
        return dict(c, value='Off', sub='Signs switched off', tone='off')
    if 'no reference images' in t:
        return dict(c, value='—', sub='No reference images', tone='warn')
    df = _frame(sign_table)
    m = re.search(r'searched (\d+) reference', t)
    n_ref = int(m.group(1)) if m else (len(df) if df is not None else 0)
    names = []
    if df is not None and {'reference', 'status'} <= set(df.columns):
        names = [str(r).replace('_', ' ') for r in df.loc[df['status'].astype(str) == 'matched', 'reference']]
    if names:
        return dict(c, value=str(len(names)), sub=', '.join(names), tone='ok')
    return dict(c, value='0', sub=f'of {n_ref} reference signs', tone='neutral')


def _ms(df, pick):
    if df is None or not {'stage', 'ms'} <= set(df.columns):
        return None
    rows = df[df['stage'].astype(str).map(pick)]
    if not len(rows):
        return None
    v = pd.to_numeric(rows['ms'], errors='coerce').dropna()
    return float(v.iloc[-1]) if len(v) else None


def _duration(ms):
    """(value, unit) for a duration in ms: '780' 'ms' or '14.7' 's'."""
    return (f'{ms / 1000:.1f}', 's') if ms >= 1000 else (f'{ms:.0f}', 'ms')


def _time(status_html, timings_table):
    c = dict(IDLE_IMAGE[3])
    df = _frame(timings_table)
    total = _ms(df, lambda s: s.startswith('gui.total'))
    if total is None:
        m = re.search(r'Total (\d+) ms', str(status_html or ''))
        total = float(m.group(1)) if m else None
    if total is None:
        return c
    pipe = _ms(df, lambda s: s == 'total')
    v, u = _duration(total)
    return dict(c, value=v, unit=u, sub=f'Pipeline {pipe:.0f} ms' if pipe is not None else 'End to end',
                tone='accent')


def image_kpis(status_html, box_table=None, sign_table=None, timings_table=None) -> list[dict]:
    """Four cards for the image tab. Idle cards (value '—') until a result is there."""
    bs = badges(status_html)
    if not any(t.startswith(('Lanes', 'Objects', 'Signs')) for _, t in bs):
        return [dict(c) for c in IDLE_IMAGE]
    return [_lanes(bs), _vehicles(bs, box_table), _signs(bs, sign_table), _time(status_html, timings_table)]


def _safety(bs, text) -> list[dict] | None:
    """The four safety cards (collision episodes, lowest TTC, ego speed, events in the report) from the status
    cards 'Collision warning: ...', 'Ego speed: ...' and 'Trip report: ...'; None when none of them is there."""
    _, fc_t = _find(bs, 'Collision warning')
    _, sp_t = _find(bs, 'Ego speed')
    _, rp_t = _find(bs, 'Trip report')
    if fc_t is None and sp_t is None and rp_t is None:
        return None
    fcw_c, ttc_c, sp_c, rp_c = (dict(c) for c in IDLE_SAFETY)
    m = re.search(r'Collision warning: (\d+) episode\(s\), (\d+) frame', fc_t or '')
    if m:
        n = int(m.group(1))
        fcw_c.update(value=str(n), tone='bad' if n else 'ok',
                     sub=f'{m.group(2)} frames with the banner' if n else 'No warning')
        low = re.search(r'Lowest in-path TTC ([\d.]+) s', fc_t)
        thr = re.search(r'below ([\d.]+) s', fc_t)
        if low:
            v = float(low.group(1))
            warn = thr is not None and v < float(thr.group(1))
            ttc_c.update(value=low.group(1), unit='s', tone='bad' if warn else 'neutral',
                         sub=f'Below the {thr.group(1)} s threshold' if warn else 'Closest in-path vehicle')
        else:
            ttc_c.update(value='—', sub='No vehicle closing in', tone='neutral')
    if sp_t is not None:
        ms = re.search(r'Ego speed: mean (\d+) km/h \(min (\d+), max (\d+)', sp_t)
        if ms:
            sp_c.update(value=ms.group(1), unit='km/h', tone='accent', sub=f'{ms.group(2)} to {ms.group(3)} km/h')
        elif 'n/a' in sp_t:
            sp_c.update(value='n/a', sub='Uncalibrated camera', tone='off')
        else:
            sp_c.update(value='—', sub='No estimate', tone='warn')
    if rp_t is not None:
        mr = re.search(r'\((\d+) event\(s\), (\d+) snapshot', rp_t)
        if mr:
            rp_c.update(value=mr.group(1), tone='accent', sub=f'In the report · {mr.group(2)} snapshot(s)')
        else:
            rp_c.update(value='!', sub='Report not written', tone='warn')
    return [fcw_c, ttc_c, sp_c, rp_c]


def video_kpis(status_html, track_table=None) -> list[dict]:
    """Video tab cards, parsed from the summary cards of on_video: frames, ms per frame, tracks, lane departure,
    then (when the status has them) collision episodes, lowest TTC, ego speed and the report's event count."""
    bs = badges(status_html)
    text = ' '.join(t for _, t in bs)
    m = re.search(r'Processed (\d+) frames', text)
    if not m:
        return [dict(c) for c in IDLE_VIDEO + IDLE_SAFETY]
    frames, speed, tracks, ldw = (dict(c) for c in IDLE_VIDEO)
    fit = 'letterboxed' if 'letterboxed' in text else 'center-cropped' if 'center-cropped' in text else ''
    size = re.search(r'Processed \d+ frames \((\d+x\d+)', text)
    frames.update(value=m.group(1), tone='accent', sub=' · '.join(p for p in (size and size.group(1), fit) if p)
                  or 'Annotated frames')
    sp = re.search(r'at (\d+) ms per frame(?: \(median (\d+)\))?', text)
    if sp:
        speed.update(value=sp.group(1), unit='ms', tone='accent',
                     sub=f'Median {sp.group(2)} ms' if sp.group(2) else 'Per frame')
    tr = re.search(r'Tracks: (\d+) in total, (\d+) seen at least twice', text)
    df = _frame(track_table)
    if tr:
        n_veh = None
        if df is not None and 'label' in df.columns:
            n_veh = int((~df['label'].astype(str).str.startswith('background')).sum())
        tracks.update(value=tr.group(2), tone='ok' if int(tr.group(2)) else 'neutral',
                      sub=f'{tr.group(1)} in total' + (f" · {n_veh} {_plural('vehicle', n_veh)}"
                                                       if n_veh is not None else ''))
    if 'Lane departure: switched off' in text:
        ldw.update(value='Off', sub='No camera gave both lanes', tone='off')
    else:
        lw = re.search(r'Lane departure: (\d+) warning episode\(s\), (\d+) frame', text)
        if lw:
            n = int(lw.group(1))
            ldw.update(value=str(n), tone='warn' if n else 'ok',
                       sub=f'{lw.group(2)} frames with the banner' if n else 'No warning')
    return [frames, speed, tracks, ldw] + (_safety(bs, text) or [])


_TONE_WORD = {'ok': 'good', 'warn': 'check', 'bad': 'failed', 'off': 'off', 'neutral': '', 'accent': '',
              'idle': 'waiting'}


def kpi_html(cards: list[dict]) -> str:
    """Render cards as a responsive grid. Numeric values carry data-count for the count-up animation
    (rsa/gui/static/app.js); the final number is already in the text, so nothing depends on the script."""
    items = []
    for i, c in enumerate(cards):
        v = _html.escape(str(c['value']))
        num = re.fullmatch(r'\d+(?:\.(\d+))?', str(c['value']))
        if num:
            dec = len(num.group(1) or '')
            v = f'<span class="rsa-num" data-count="{v}" data-decimals="{dec}">{v}</span>'
        unit = f'<small>{_html.escape(c["unit"])}</small>' if c.get('unit') else ''
        word = _TONE_WORD.get(c['tone'], '')
        sr = f'<span class="rsa-sr">({word})</span>' if word else ''
        items.append(
            f'<div class="rsa-kpi" data-tone="{c["tone"]}" data-key="{c["key"]}" style="--i:{i}">'
            f'<div class="rsa-kpi-top"><span class="rsa-kpi-icon">{icon(c["icon"])}</span>'
            f'<span class="rsa-kpi-label">{_html.escape(c["label"])}</span><i class="rsa-kpi-dot" aria-hidden="true"></i>'
            f'</div><div class="rsa-kpi-value">{v}{unit}{sr}</div>'
            f'<div class="rsa-kpi-sub" title="{_html.escape(c["sub"])}">{_html.escape(c["sub"])}</div></div>')
    state = 'idle' if all(c['tone'] == 'idle' for c in cards) else 'done'
    return f'<section class="rsa-kpis" data-state="{state}" aria-label="Summary">{"".join(items)}</section>'


# ---------------------------------------------------------------- thermal tab (rsa.gui.thermal_tab.on_thermal)
# Same rule as the image cards: read only from what on_thermal returned (status cards, box table, timings).

IDLE_THERMAL = [card('people', 'People', sub='Thermal CNN · person', icon_name='person'),
                card('bicycles', 'Bicycles', sub='Thermal CNN · bicycle', icon_name='bike'),
                card('cars', 'Cars', sub='Thermal CNN · car', icon_name='car'),
                card('time', 'Time', sub='End to end', icon_name='clock')]


def thermal_kpis(status_html, box_table=None, timings_table=None) -> list[dict]:
    """Four cards for the Thermal tab: people, bicycles, cars (boxes the thermal CNN gave that class, status
    'processed'), and the total time. Idle until a result is there; '—' with 'Model not installed' when the
    status says so; 'Off' when the input failed."""
    bs = badges(status_html)
    if not any(t.startswith(('Thermal model', 'Objects (thermal CNN)', 'Input')) for _, t in bs):
        return [dict(c) for c in IDLE_THERMAL]
    people, bikes, cars, time_c = (dict(c) for c in IDLE_THERMAL)
    _, model_t = _find(bs, 'Thermal model')
    kind_in, _ = _find(bs, 'Input')
    _, obj_t = _find(bs, 'Objects (thermal CNN')
    manual = obj_t is not None and 'manual' in obj_t.lower()
    if model_t is not None and 'not installed' in model_t:
        for c in (people, bikes, cars):
            c.update(value='—', sub='Model not installed', tone='off')
    elif kind_in == 'bad':
        for c in (people, bikes, cars):
            c.update(value='—', sub='No frame analysed', tone='off')
    else:
        df = _frame(box_table)
        counts = {'person': 0, 'bicycle': 0, 'car': 0}
        n_bg = 0
        if df is not None and {'status', 'predicted_class'} <= set(df.columns) and len(df):
            st, cls = df['status'].astype(str), df['predicted_class'].astype(str)
            for k in counts:
                counts[k] = int(((st == 'processed') & (cls == k)).sum())
            n_bg = int(st.str.startswith('rejected').sum())
        for c, k, word in ((people, 'person', 'person'), (bikes, 'bicycle', 'bicycle'), (cars, 'car', 'car')):
            n = counts[k]
            sub = 'Thermal CNN · ' + word
            if k == 'bicycle' and n:
                sub = 'Few test examples: check'
            elif not n:
                sub = 'None found' if not manual else 'None in your boxes'
            c.update(value=str(n), tone=('warn' if k == 'bicycle' else 'ok') if n else 'neutral', sub=sub)
        if n_bg and not any(counts.values()):
            cars['sub'] = f'{n_bg} box{"es" if n_bg != 1 else ""} rejected as background'
    df_t = _frame(timings_table)
    total = _ms(df_t, lambda s: s.startswith('gui.thermal_total'))
    if total is None:
        m = re.search(r'Total (\d+) ms', str(status_html or ''))
        total = float(m.group(1)) if m else None
    if total is not None:
        v, u = _duration(total)
        det = None if manual else _ms(df_t, lambda s: s == 'thermal.proposals')
        time_c.update(value=v, unit=u, tone='accent',
                      sub=f'Detector {det:.0f} ms' if det is not None else 'End to end')
    return [people, bikes, cars, time_c]
