"""Static HTML pieces of the GUI (header, card headings, status badges, icons).

Pure string builders with no gradio import, so they are cheap to test. The look comes from
rsa/gui/static/style.css; everything here also reads fine without it (plain text, inline SVG icons).
"""
from __future__ import annotations

import re

# 24x24 stroke icons (drawn for this project in the usual 2 px outline style), used inline so the page
# makes no request for icon fonts or sprites.
_ICON_PATHS = {
    'lanes': '<path d="M8 3 4 21"/><path d="M16 3l4 18"/><path d="M12 4v3"/><path d="M12 11v3"/><path d="M12 18v3"/>',
    'car': ('<path d="M5 17h14"/><path d="M5.5 11 7.6 6.6A2 2 0 0 1 9.4 5.5h5.2a2 2 0 0 1 1.8 1.1L18.5 11"/>'
            '<rect x="3" y="11" width="18" height="6" rx="2"/><path d="M6 17v2"/><path d="M18 17v2"/>'
            '<circle cx="7.5" cy="14" r=".6"/><circle cx="16.5" cy="14" r=".6"/>'),
    'sign': '<path d="M12 2.8 21.2 12 12 21.2 2.8 12z"/><path d="M12 8v4.5"/><path d="M12 15.8v.2"/>',
    'clock': '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    'frames': ('<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M7 5v14"/><path d="M17 5v14"/>'
               '<path d="M3 9.5h4"/><path d="M3 14.5h4"/><path d="M17 9.5h4"/><path d="M17 14.5h4"/>'),
    'gauge': '<path d="M4.9 17.5a8.5 8.5 0 1 1 14.2 0"/><path d="m12 13 3.5-4"/><circle cx="12" cy="13" r="1.2"/>',
    'tracks': ('<circle cx="6" cy="18" r="2"/><circle cx="18" cy="6" r="2"/>'
               '<path d="M8 18h5a3 3 0 0 0 0-6h-2a3 3 0 0 1 0-6h5"/>'),
    'alert': '<path d="M12 4 2.8 19.5h18.4z"/><path d="M12 10v4"/><path d="M12 16.8v.2"/>',
    'check': '<path d="m5 12.5 4.2 4.2L19 7"/>',
    'x': '<path d="M7 7l10 10"/><path d="M17 7 7 17"/>',
    'info': '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 7.8v.2"/>',
    'spark': '<path d="M12 3v4"/><path d="M12 17v4"/><path d="M3 12h4"/><path d="M17 12h4"/><path d="m6 6 2.5 2.5"/><path d="m15.5 15.5 2.5 2.5"/><path d="m6 18 2.5-2.5"/><path d="m15.5 8.5 2.5-2.5"/>',
    'shield': '<path d="M12 3 4.5 6v5.5c0 4.6 3.2 8.2 7.5 9.5 4.3-1.3 7.5-4.9 7.5-9.5V6z"/><path d="m9 12 2.2 2.2L15.5 10"/>',
    # video safety features (collision warning, time-to-collision, ego speed, trip report)
    'impact': ('<path d="M12 3.5 13.6 8l4.6-1.5-2 4.3 4.3 2-4.6 1.4 1.4 4.6-4.3-2.2L12 20.5l-1.4-3.9-4.3 2.2 1.4-4.6'
               '-4.6-1.4 4.3-2-2-4.3L10.4 8z"/>'),
    'timer': '<circle cx="12" cy="13.5" r="7.5"/><path d="M12 10v3.5l2.5 1.8"/><path d="M9.5 2.8h5"/><path d="M12 2.8V6"/>',
    'speedo': ('<path d="M3.6 17a8.5 8.5 0 1 1 16.8 0"/><path d="m12 16 3.8-5"/><circle cx="12" cy="16" r="1.1"/>'
               '<path d="M6.3 13.2h1.2"/><path d="M12 7.5v1.2"/><path d="M16.5 13.2h1.2"/>'),
    'report': '<path d="M7 3h7l4 4v14H7z"/><path d="M14 3v4h4"/><path d="M10 12h5"/><path d="M10 16h5"/>',
    # thermal tab
    'thermo': ('<path d="M14 14.8V5a2 2 0 0 0-4 0v9.8a4 4 0 1 0 4 0z"/><path d="M12 10v7"/><path d="M17.5 6h2"/>'
               '<path d="M17.5 9.5h2"/>'),
    'person': ('<circle cx="12" cy="4.8" r="2"/><path d="M12 8.5v6.5"/><path d="m8.2 11.2 3.8-2.4 3.8 2.4"/>'
               '<path d="m9.5 21 2.5-6 2.5 6"/>'),
    'bike': ('<circle cx="5.8" cy="16" r="3.6"/><circle cx="18.2" cy="16" r="3.6"/><path d="M5.8 16 9.5 9h6l2.7 7"/>'
             '<path d="M9.5 9 12.6 16h-6.8"/><path d="M8.3 6.2h2.6"/><path d="M15 6.2h2.2l-1.7 2.8"/>'),
    'chip': ('<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2.8V6M15 2.8V6M9 18v3.2M15 18v3.2M2.8 9H6'
             'M2.8 15H6M18 9h3.2M18 15h3.2"/>'),
    'lock': '<rect x="4.5" y="10.5" width="15" height="10" rx="2"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/>',
    'nosign': '<circle cx="12" cy="12" r="9"/><path d="m5.6 5.6 12.8 12.8"/>',
    'download': '<path d="M12 4v11"/><path d="m7.5 10.5 4.5 4.5 4.5-4.5"/><path d="M5 20h14"/>',
}


def icon(name: str, cls: str = 'rsa-ico') -> str:
    """Inline SVG icon (decorative: aria-hidden)."""
    return (f'<svg class="{cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">'
            f'{_ICON_PATHS[name]}</svg>')


_KIND_ICON = {'ok': 'check', 'warn': 'alert', 'bad': 'x', 'info': 'info'}
_KIND_WORD = {'ok': 'OK', 'warn': 'Warning', 'bad': 'Error', 'info': 'Note'}
# "Lanes: ...", "Objects (auto, detector): ...", "Lane departure: ..." -> bold lead-in up to the colon.
_LEAD = re.compile(r'^([A-Z][A-Za-z ]{1,20}(?: \([^():<>]{1,26}\))?:)(\s)')


def badge_html(kind: str, text: str) -> str:
    """One status message as a card: icon + text. kind: ok | warn | bad | info.

    text is already HTML-safe (the callers escape the user-controlled parts) and is kept verbatim, so
    every substring of it is still in the returned HTML; a short "Topic:" lead-in is only wrapped in <b>.
    The outer element keeps class="rsa-badge" exactly (tests look for it); the kind is a data attribute.
    """
    kind = kind if kind in _KIND_ICON else 'info'
    body = _LEAD.sub(r'<b>\1</b>\2', text, count=1)
    return (f'<div class="rsa-badge" data-kind="{kind}" role="note">'
            f'<span class="rsa-badge-icon" title="{_KIND_WORD[kind]}">{icon(_KIND_ICON[kind])}</span>'
            f'<span class="rsa-badge-text">{body}</span></div>')


def header_html() -> str:
    """Product header: logo mark, name, tagline and the live status pill (driven by rsa/gui/static/app.js;
    without the script it simply says Ready)."""
    logo = ('<svg viewBox="0 0 40 40" aria-hidden="true" focusable="false">'
            '<defs><linearGradient id="rsa-lg" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="0" stop-color="#22d3ee"/><stop offset=".55" stop-color="#818cf8"/>'
            '<stop offset="1" stop-color="#c084fc"/></linearGradient></defs>'
            '<path d="M17.2 8 9 32" stroke="url(#rsa-lg)" stroke-width="3" stroke-linecap="round"/>'
            '<path d="M22.8 8 31 32" stroke="url(#rsa-lg)" stroke-width="3" stroke-linecap="round"/>'
            '<path d="M20 11v3.2M20 19v4M20 27.5v4.5" stroke="#e7ecf5" stroke-opacity=".85" stroke-width="2.4" '
            'stroke-linecap="round"/></svg>')
    return (
        '<header class="rsa-top">'
        '<div class="rsa-brand">'
        f'<div class="rsa-logo">{logo}</div>'
        '<div class="rsa-brand-text">'
        '<h1>Road Scene Analyzer</h1>'
        '<p>Lanes, vehicles, signs and distances from a single road photo or clip.</p>'
        '</div></div>'
        '<div class="rsa-top-right">'
        f'<span class="rsa-chip" title="Everything runs on this computer; nothing is uploaded.">{icon("shield")}'
        'Runs locally</span>'
        '<span id="rsa-pill" class="rsa-pill" data-state="idle" role="status" aria-live="polite">'
        '<i class="rsa-pill-dot" aria-hidden="true"></i><span class="rsa-pill-text">Ready</span></span>'
        '</div></header>'
    )


def card_head(step: str, title: str, sub: str = '', icon_name: str | None = None) -> str:
    """Small heading inside a card: a step number or icon chip, a title and a muted one-line hint."""
    mark = icon(icon_name) if icon_name else step
    sub_html = f'<p>{sub}</p>' if sub else ''
    return (f'<div class="rsa-head"><span class="rsa-step" aria-hidden="true">{mark}</span>'
            f'<div><h3>{title}</h3>{sub_html}</div></div>')


def help_text(text: str) -> str:
    """Muted helper line."""
    return f'<p class="rsa-help">{text}</p>'


# ---------------------------------------------------------------- thermal tab (rsa/gui/thermal_tab.py)
# Builders for the Thermal tab's static and status cards. Facts only (rsa.thermal decides weights and reads the
# test scores); the tab is separate from the Image and Video tabs and shares only the look.

_THERMAL_REQS = [
    ('thermo', 'Thermal frames only',
     '8-bit LWIR, white-hot gray, like FLIR Boson / ADAS (640&times;512). RGB photos are not valid input; '
     'colour-mapped thermal is turned gray (accuracy unknown).'),
    ('person', 'People, bicycles and cars',
     'Our ObjectCNN trained on FLIR ADAS v2 thermal crops (E13); the COCO detector only proposes boxes. '
     'Bicycles: few test examples.'),
    ('nosign', 'Not in this tab',
     'Lanes, signs, distances and speed: there is no thermal camera calibration.'),
]


def thermal_requirements_html() -> str:
    """The "Before you use the thermal model" card: three short points with icons (input, classes, what is not
    available)."""
    items = ''.join(
        f'<li class="rsa-treq-item"><span class="rsa-treq-ico">{icon(ic)}</span>'
        f'<div><b>{title}</b><p>{body}</p></div></li>' for ic, title, body in _THERMAL_REQS)
    head = card_head('', 'Before you use the thermal model',
                     'Its own model and rules, separate from the Image and Video tabs', icon_name='thermo')
    return (f'<section class="rsa-treq" aria-label="Before you use the thermal model">{head}'
            f'<ul class="rsa-treq-grid">{items}</ul></section>')


def _esc(v) -> str:
    import html as _h
    return _h.escape(str(v))


def thermal_model_card_html(info: dict | None) -> str:
    """Model status strip under the requirements: 'ready' (which run, its validation macro-F1, how it was chosen)
    or 'not installed' (why, and the two commands that install it). info: rsa.thermal.choose_thermal_weights output."""
    info = info or {}
    if info.get('weights'):
        val = info.get('val_f1')
        val_txt = f'{val:.3f}' if isinstance(val, (int, float)) else 'n/a'
        n = len(info.get('candidates') or []) or 1
        how = (f'best validation macro-F1 of {n} run{"s" if n != 1 else ""}' if info.get('mode') == 'auto'
               else 'set in configs/demo.yaml')
        return (f'<div class="rsa-tmodel" data-state="ready" role="status">'
                f'<span class="rsa-tmodel-ico">{icon("check")}</span>'
                f'<div class="rsa-tmodel-main"><h3>Thermal model ready</h3>'
                f'<p>{_esc(info.get("run") or "custom weights")} &middot; chosen by {_esc(how)} &middot; test scores in '
                f'the <b>Model</b> tab</p></div>'
                f'<dl class="rsa-tmodel-facts"><div><dt>Val macro-F1</dt><dd>{val_txt}</dd></div>'
                f'<div><dt>Weights</dt><dd>This computer</dd></div></dl></div>')
    steps = ''.join(f'<li><code>{_esc(c)}</code></li>' for c in
                    ('.venv/bin/python tools/kaggle/driver.py download',
                     '.venv/bin/python tools/kaggle/driver.py unpack'))
    reason = _esc(info.get('reason') or 'no thermal weights found')
    return (f'<div class="rsa-tmodel" data-state="missing" role="status">'
            f'<span class="rsa-tmodel-ico">{icon("alert")}</span>'
            f'<div class="rsa-tmodel-main"><h3>Thermal model not installed</h3><p>{reason}</p>'
            f'<p class="rsa-tmodel-why"><b>Why:</b> the file <code>runs/thermal_finetune_s1/best.pt</code> is missing '
            f'(it is part of the repository). Until it is back, a dropped frame is still shown in the colour map, '
            f'without boxes.</p></div>'
            f'<div class="rsa-tmodel-install"><p class="rsa-tmodel-why"><b>Install</b> from the project folder once the '
            f'Kaggle run has finished:</p><ol class="rsa-tmodel-steps">{steps}</ol>'
            f'<p class="rsa-help">Files land in <code>runs/thermal_*_s*/</code>; then reload or press Analyze. '
            f'Details: <code>tools/kaggle/README.md</code>.</p></div></div>')


def _pm(v) -> str:
    mean, std = v if isinstance(v, (tuple, list)) else (v, None)
    if mean is None or mean != mean:
        return '—'
    return f'{mean:.3f}' + (f' <small>± {std:.3f}</small>' if std is not None and std == std else '')


def thermal_model_details_html(info: dict | None, scores: dict | None) -> str:
    """The Model tab: which weights and why (all thermal runs with their validation macro-F1), then the E13 test
    scores from runs/E13/metrics.json when they exist ('training results not installed yet' otherwise). The test
    scores are information only: they never choose the weights."""
    info = info or {}
    parts = []
    if info.get('weights'):
        parts.append(f'<dl class="rsa-tdl"><div><dt>Weights</dt><dd><code>{_esc(info["weights"])}</code></dd></div>'
                     f'<div><dt>Chosen by</dt><dd>{_esc(info.get("reason", ""))}</dd></div>'
                     '<div><dt>Model</dt><dd>ObjectCNN (same architecture as the Image tab), 64 px crops with 10 % '
                     'padding, gray frame replicated to 3 channels</dd></div>'
                     '<div><dt>Classes</dt><dd>background, person, bicycle, car</dd></div>'
                     '<div><dt>Data</dt><dd>Teledyne FLIR ADAS v2 thermal (E13), trained on a Kaggle GPU</dd></div>'
                     '</dl>')
    else:
        parts.append(f'<p class="rsa-tempty">{icon("info")}<span>No thermal weights here yet: '
                     f'{_esc(info.get("reason", ""))}.</span></p>')
    cands = info.get('candidates') or []
    if cands:
        sel = ' class="rsa-tsel"'
        rows = ''.join(
            f'<tr{sel if c.get("weights") == info.get("weights") else ""}>'
            f'<td>{_esc(c["run"])}</td><td>{_pm((c.get("val_f1"), None))}</td><td>{_esc(c.get("source", ""))}</td></tr>'
            for c in cands)
        parts.append('<h4>Thermal runs (validation macro-F1)</h4><div class="rsa-ttable"><table><thead><tr><th>run</th>'
                     f'<th>val macro-F1</th><th>from</th></tr></thead><tbody>{rows}</tbody></table></div>')
    if scores:
        cls = scores.get('classes') or []
        head = ''.join(f'<th>F1 {_esc(c)}</th>' for c in cls)
        for s in scores.get('sets') or []:
            body = ''.join(
                f'<tr><td>{_esc(r["arm"])}</td><td>{r.get("seeds", "")}</td><td>{_pm(r.get("accuracy"))}</td>'
                f'<td>{_pm(r.get("macro_f1"))}</td>' + ''.join(f'<td>{_pm(r.get(f"f1_{c}"))}</td>' for c in cls)
                + '</tr>' for r in s['rows'])
            n = f' · {s["n"]} crops' if s.get('n') else ''
            parts.append(f'<h4>E13 test: {_esc(s["label"])}{n}</h4><div class="rsa-ttable"><table><thead><tr>'
                         f'<th>arm</th><th>seeds</th><th>accuracy</th><th>macro-F1</th>{head}</tr></thead>'
                         f'<tbody>{body}</tbody></table></div>')
        low = scores.get('low_support') or []
        low_txt = (f' Low support on the video test: {_esc(", ".join(low))} (fewer than 50 crops or 3 videos).'
                   if low else '')
        parts.append(f'<p class="rsa-help">Mean ± std over seeds, plain argmax. Shown for information only: the weights '
                     f'were chosen on validation, never on these numbers.{low_txt}</p>')
    else:
        parts.append(f'<p class="rsa-tempty">{icon("report")}<span>Training results not installed yet: '
                     '<code>runs/E13/metrics.json</code> appears once the Kaggle run is unpacked.</span></p>')
    return f'<div class="rsa-tmodel-details">{"".join(parts)}</div>'


def thermal_legend_html() -> str:
    """Class colour key for the thermal viewer (the same colours as rsa.thermal.CLASS_COLORS)."""
    return ('<div class="rsa-tlegend" aria-label="Box colours">'
            '<span data-c="person"><i></i>person</span><span data-c="bicycle"><i></i>bicycle</span>'
            '<span data-c="car"><i></i>car</span><span data-c="bg"><i></i>background</span>'
            '<em>Display only: the model always sees the gray frame.</em></div>')
