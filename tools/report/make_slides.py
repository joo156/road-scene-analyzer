"""Build the presentation deck docs/Road_Scene_Analyzer.pptx from the measured results.

Numbers are copied from docs/results.md (which copies runs/*/metrics.md). Images come from
docs/figures/ (rendered by tools/demo/make_examples.py, the E9/E10 runners and GUI screenshots; the .jpg files
are not committed). Needs python-pptx and pillow:
    python -m venv /tmp/pptxenv && /tmp/pptxenv/bin/pip install python-pptx==1.0.2 pillow
    /tmp/pptxenv/bin/python tools/report/make_slides.py
"""
import os

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIG = os.path.join(ROOT, 'docs', 'figures')
OUT = os.path.join(ROOT, 'docs', 'Road_Scene_Analyzer.pptx')
TMP = os.path.join(FIG, '_slide_tmp')

# ---- theme: night highway. Asphalt dark, lane-paint yellow accent, the overlay's own green and blue
BG = RGBColor(0x0D, 0x11, 0x17)
PANEL = RGBColor(0x16, 0x1D, 0x26)
PANEL2 = RGBColor(0x1F, 0x29, 0x34)
EDGE = RGBColor(0x2C, 0x38, 0x46)
TEXT = RGBColor(0xEC, 0xF0, 0xF4)
MUTED = RGBColor(0x94, 0xA3, 0xB3)
DIM = RGBColor(0x5F, 0x6E, 0x7E)
YELLOW = RGBColor(0xF5, 0xC5, 0x18)
GREEN = RGBColor(0x2E, 0xD5, 0x73)
BLUE = RGBColor(0x3B, 0xA4, 0xF6)
RED = RGBColor(0xF2, 0x5F, 0x5C)
GREYBAR = RGBColor(0x5B, 0x6A, 0x7A)
HEAD, BODY, PUNCH = 'Arial', 'Calibri', 'Arial Black'

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5
os.makedirs(TMP, exist_ok=True)


def fig(name):
    p = os.path.join(FIG, name)
    if not os.path.exists(p):
        raise SystemExit(f'missing figure {p}: see the docstring')
    return p


# ---- primitives ---------------------------------------------------------------------------------
def new_slide(notes=None, section=None):
    s = prs.slides.add_slide(BLANK)
    f = s.background.fill
    f.solid()
    f.fore_color.rgb = BG
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    n = len(prs.slides)
    if n > 1:
        text(s, W - 1.1, H - 0.42, 0.6, 0.3, str(n), size=10, color=DIM, align=PP_ALIGN.RIGHT)
        if section:
            text(s, 0.6, H - 0.42, 6, 0.3, section.upper(), size=9, color=DIM, bold=True)
    return s


def rect(slide, x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, line=None, radius=None, name=None):
    r = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        r.adjustments[0] = radius
    if fill is None:
        r.fill.background()
    else:
        r.fill.solid()
        r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
        r.line.width = Pt(1)
    r.shadow.inherit = False
    if name:
        r.name = name
    return r


def card(slide, x, y, w, h, fill=PANEL, line=EDGE):
    return rect(slide, x, y, w, h, fill, MSO_SHAPE.ROUNDED_RECTANGLE, line=line, radius=0.06)


def text(slide, x, y, w, h, runs, size=16, color=TEXT, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, spacing=6):
    """runs: str or list of paragraphs; a paragraph is str or list of (text, dict) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(spacing)
        for t, o in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = t
            r.font.size = Pt(o.get('size', size))
            r.font.bold = o.get('bold', bold)
            r.font.italic = o.get('italic', False)
            r.font.name = o.get('font', font)
            r.font.color.rgb = o.get('color', color)
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=TEXT, gap=9, mark=YELLOW):
    """items: str or (bold head, rest)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        head, rest = it if isinstance(it, tuple) else (None, it)
        r0 = p.add_run()
        r0.text = '\u25AC  '
        r0.font.size = Pt(size - 5)
        r0.font.color.rgb = mark
        if head:
            r = p.add_run()
            r.text = head + ' '
            r.font.bold = True
            r.font.size = Pt(size)
            r.font.name = BODY
            r.font.color.rgb = color
        r = p.add_run()
        r.text = rest
        r.font.size = Pt(size)
        r.font.name = BODY
        r.font.color.rgb = MUTED if head else color
    return tb


def dashes(slide, x, y, n=3, w=0.42, color=YELLOW):
    """The deck's motif: a short run of lane-marking dashes."""
    for i in range(n):
        rect(slide, x + i * (w + 0.18), y, w, 0.07, color)


def title(slide, t, sub=None, kicker=None):
    if kicker:
        text(slide, 0.6, 0.32, 9, 0.3, kicker.upper(), size=11, bold=True, color=YELLOW, name='Kicker')
    text(slide, 0.6, 0.55, W - 1.2, 0.75, t, size=30, bold=True, font=HEAD, color=TEXT, name='Title')
    dashes(slide, 0.62, 1.32)
    if sub:
        text(slide, 0.6, 1.45, W - 1.2, 0.45, sub, size=15, color=MUTED, name='Subtitle')


def _round(pic, pct=3500):
    """Rounded corners on a picture via its preset geometry (pct of the short side, 1/100000 units)."""
    sp = pic._element.spPr
    geom = sp.find(qn('a:prstGeom'))
    geom.set('prst', 'roundRect')
    av = geom.find(qn('a:avLst'))
    if av is None:
        av = geom.makeelement(qn('a:avLst'), {})
        geom.append(av)
    for g in list(av):
        av.remove(g)
    gd = av.makeelement(qn('a:gd'), {'name': 'adj', 'fmla': f'val {pct}'})
    av.append(gd)


def picture(slide, path, x, y, w, h, round_pct=3000, border=EDGE, crop=None):
    """Place an image filling the w x h box exactly, centre-cropping to the box aspect.
    crop: optional (left, top, right, bottom) fractions applied first."""
    iw, ih = Image.open(path).size
    l, t, r, b = crop or (0, 0, 0, 0)
    vis_w, vis_h = iw * (1 - l - r), ih * (1 - t - b)
    box = w / h
    if vis_w / vis_h > box:            # too wide: trim the sides
        extra = (vis_w - vis_h * box) / iw / 2
        l, r = l + extra, r + extra
    else:                               # too tall: trim top and bottom
        extra = (vis_h - vis_w / box) / ih / 2
        t, b = t + extra, b + extra
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    pic.crop_left, pic.crop_top, pic.crop_right, pic.crop_bottom = l, t, r, b
    if round_pct:
        _round(pic, round_pct)
    if border is not None:
        pic.line.color.rgb = border
        pic.line.width = Pt(1)
    return pic


def hero(src, name, size=(2400, 1350), side='left', strength=0.92, bottom=0.0, crop_top=0.0):
    """Full-bleed background: the image with a dark gradient baked in (pptx has no image transparency)."""
    out = os.path.join(TMP, name)
    im = Image.open(src).convert('RGB')
    im = im.crop((0, int(im.height * crop_top), im.width, im.height))
    sw, sh = size
    scale = max(sw / im.width, sh / im.height)
    im = im.resize((int(im.width * scale + 1), int(im.height * scale + 1)), Image.LANCZOS)
    left, top = (im.width - sw) // 2, (im.height - sh) // 2
    im = im.crop((left, top, left + sw, top + sh))
    shade = Image.new('L', (sw, sh), 0)
    d = ImageDraw.Draw(shade)
    for x in range(sw):
        f = x / sw if side == 'right' else 1 - x / sw
        a = strength * min(1.0, max(0.0, (f - 0.3) / 0.3)) ** 1.2
        d.line([(x, 0), (x, sh)], fill=int(255 * a))
    if bottom:
        for y in range(sh):
            f = max(0.0, (y / sh - (1 - bottom)) / bottom)
            if f > 0:
                row = shade.crop((0, y, sw, y + 1))
                row = row.point(lambda v, f=f: int(max(v, 255 * 0.95 * f)))
                shade.paste(row, (0, y))
    dark = Image.new('RGB', (sw, sh), (13, 17, 23))
    Image.composite(dark, im, shade).save(out, quality=90)
    return out


def stat(slide, x, y, w, big, label, accent=YELLOW, h=1.55, big_size=None):
    big_size = big_size or (34 if len(big) <= 9 else 26)
    ly = 0.2 + big_size / 40
    card(slide, x, y, w, h)
    rect(slide, x, y + 0.25, 0.06, h - 0.5, accent)
    text(slide, x + 0.3, y + 0.12, w - 0.45, 0.8, big, size=big_size,
         bold=True, font=PUNCH, color=accent)
    text(slide, x + 0.3, y + ly, w - 0.45, h - ly, label, size=13, color=MUTED)


def pill(slide, x, y, t, fill=PANEL2, color=TEXT, size=12, w=None):
    w = w or (0.2 + 0.085 * len(t) * size / 12)
    r = rect(slide, x, y, w, 0.34, fill, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    tf = r.text_frame
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = t
    run.font.size = Pt(size)
    run.font.bold = True
    run.font.name = BODY
    run.font.color.rgb = color
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    return w


def badge(slide, x, y, n, fill=YELLOW, color=BG, d=0.42):
    c = rect(slide, x, y, d, d, fill, MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size = Pt(14)
    r.font.bold = True
    r.font.name = HEAD
    r.font.color.rgb = color


def arrow(slide, x1, y1, x2, y2, color=YELLOW, width=2.0):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn('a:tailEnd'), {'type': 'triangle', 'w': 'med', 'len': 'med'})
    ln.append(tail)
    return c


def bar_chart(slide, x, y, w, h, cats, series, colors, title_txt, number_format='0.00', vmax=None,
              legend=True, horizontal=False, label_size=12, gap=70):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.name = BODY
    ch.font.color.rgb = MUTED
    ch.has_title = True
    ch.chart_title.text_frame.text = title_txt
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size = Pt(14)
    tp.runs[0].font.bold = True
    tp.runs[0].font.name = BODY
    tp.runs[0].font.color.rgb = TEXT
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
        ch.legend.font.name = BODY
        ch.legend.font.color.rgb = MUTED
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = EDGE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = DIM
    va.tick_labels.number_format = number_format
    va.tick_labels.number_format_is_linked = False
    if vmax is not None:
        va.maximum_scale = vmax
        va.minimum_scale = 0
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = TEXT
    ca.format.line.color.rgb = EDGE
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = -8
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = number_format
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(label_size)
    dl.font.bold = True
    dl.font.color.rgb = TEXT
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = c
    return ch


def source(slide, t):
    text(slide, 0.6, H - 0.78, W - 2.0, 0.32, t, size=10.5, color=DIM, name='Source')


# ==================================================================================================
# 1 Title
s = new_slide('Introduce the team and the one-sentence goal: lanes, vehicles and signs from a dash-cam frame, '
              'classical geometry where it is enough and our own CNNs where it is not.')
s.shapes.add_picture(hero(fig('gui_overlay_1.jpg'), 'hero_title.jpg', side='left', strength=0.97),
                     0, 0, prs.slide_width, prs.slide_height)
text(s, 0.7, 1.05, 7, 0.4, 'CSE 353 COMPUTER VISION  \u00B7  FINAL PROJECT', size=12, bold=True, color=YELLOW)
text(s, 0.7, 1.55, 7.5, 2.2, [[('Road Scene', {})], [('Analyzer', {'color': YELLOW})]], size=60, bold=True,
     font=PUNCH, spacing=0)
dashes(s, 0.74, 3.75, n=4, w=0.55)
text(s, 0.7, 4.05, 6.6, 1.1, 'Lanes, vehicles and signs from road photos and video, with classical geometry '
     'and two CNNs we wrote and trained ourselves.', size=18, color=MUTED)
for col, people in enumerate([[('Mohamed Sameh', '23-101051'), ('Hana Medhat', '23-101222'), ('Yomna', '24-101459')],
                               [('Jana Shaheen', '21-101165'), ('Yousef Alaa', '23-101037')]]):
    text(s, 0.7 + col * 3.35, 5.25, 3.3, 1.5, [[(n, {'bold': True}), ('   ' + i_, {'color': MUTED})] for n, i_ in people],
         size=15, spacing=3)

# 2 What it does
s = new_slide('One frame in, four records out. Walk through the example: the boxes come from a proposer, '
              'the class is always from our CNN. Failure is a status, never hidden.', 'The problem')
title(s, 'One frame in, four records out', 'Every output is drawn from one result record, so they always agree',
      'The problem')
picture(s, os.path.join(ROOT, 'samples', 'road_01.jpg'), 0.6, 2.15, 3.7, 2.68)
text(s, 0.6, 4.92, 3.7, 0.3, 'INPUT', size=11, bold=True, color=YELLOW)
bullets(s, 0.6, 5.22, 3.8, 1.5, [('Photo or video,', 'normalized to 1280x720'),
                                 ('Boxes:', 'CSV, clicks, or proposed automatically'),
                                 ('Camera:', '4 road points in a YAML file')], size=13, gap=4)
arrow(s, 4.5, 3.5, 5.15, 3.5, width=3)
picture(s, fig('gui_overlay_1.jpg'), 5.3, 2.15, 4.75, 2.68)
picture(s, fig('gui_bev_1.jpg'), 10.2, 2.15, 2.53, 2.68)
text(s, 5.3, 4.92, 7.4, 0.3, 'OUTPUT', size=11, bold=True, color=YELLOW)
for i, (h_, b_) in enumerate([('Overlay', 'lanes, class + probability, distance, sign outline'),
                              ("Bird's-eye view", 'rectified road with fitted lanes'),
                              ('Prediction CSV', 'every input box + predicted_class + status'),
                              ('Geometry JSON', 'homography, lane fit, sign status; video: tracks')]):
    xx, yy = 5.3 + (i % 2) * 3.75, 5.22 + (i // 2) * 0.72
    text(s, xx, yy, 3.6, 0.7, [[(h_ + '  ', {'bold': True}), (b_, {'color': MUTED})]], size=13)

# 3 Data
s = new_slide('Two public datasets. Splits are made once, before any cropping, and frames of one drive stay '
              'in one split. The test set is used once at the end.', 'Data')
title(s, 'Two public datasets, split before any cropping', 'Frames of one drive stay in one split; '
      'thresholds are tuned on validation; test is used once', 'Datasets and challenges')
stat(s, 0.6, 2.15, 2.95, '2,782', 'TuSimple test frames (3,066 train, 560 val), labeled lanes', accent=GREEN)
stat(s, 3.7, 2.15, 2.95, '7,731', 'BDD100K test crops: car, bus, motorcycle, background', accent=BLUE)
stat(s, 0.6, 3.85, 2.95, '175', 'test motorcycles: the rare, hard class', accent=RED)
stat(s, 3.7, 3.85, 2.95, '23', 'real signs in 21 Wikimedia photos + 4 negatives')
bar_chart(s, 7.0, 1.95, 5.8, 3.75, ['easy', 'shadow', 'night', 'faded'],
          [('test images', (1814, 849, 106, 13))], [YELLOW], 'TuSimple test frames by challenge',
          number_format='#,##0', legend=False)
card(s, 0.6, 5.6, 12.13, 0.95, fill=PANEL2)
text(s, 0.85, 5.72, 11.7, 0.8, [[('Disclosed substitutes  ', {'bold': True, 'color': YELLOW}),
                                 ('pseudo-label boxes on 60 TuSimple frames (6 corrected by hand); MUTCD sign artwork '
                                  'as references; camera points from the median of training labels. Easy / moderate / '
                                  'difficult fixed by rule before scoring.', {'color': MUTED})]], size=13.5)
source(s, 'Lane levels 1,387 / 1,217 / 178 frames.  Object levels 1,217 / 2,972 / 3,542 crops.')

# 4 Classical pipeline
s = new_slide('Three branches on one frame. Name each OpenCV / SciPy / scikit-learn operation as you go.',
              'Classical pipeline')
title(s, 'Three branches, one frame, one output record', 'Blue boxes are our CNNs; everything else is '
      'classical OpenCV, SciPy and scikit-learn', 'Classical pipeline')
card(s, 0.6, 2.1, 7.25, 4.6, fill=RGBColor(0xF4, 0xF6, 0xF8), line=None)
picture(s, fig('fig_pipeline.png'), 0.75, 2.3, 6.95, 4.2, round_pct=0, border=None)
for i, (h_, b_) in enumerate([('Candidates', 'HSV white/yellow mask + white top-hat + Sobel-x, inside a road ROI'),
                              ('Rectify', 'cv2 homography from 4 road points to a 640x720 top view (arbitrary scale)'),
                              ('Fit', 'histogram peaks near the expected position, RANSAC  x = a\u00B7y + b,  8 px'),
                              ('Signs', 'SIFT, ratio 0.75, RANSAC homography, convex-outline check'),
                              ('Fail loudly', 'too few inliers \u2192 insufficient_evidence, never a guess')]):
    yy = 2.15 + i * 0.9
    badge(s, 8.2, yy, i + 1)
    text(s, 8.8, yy - 0.04, 4.0, 0.9, [[(h_, {'bold': True})], [(b_, {'color': MUTED, 'size': 12.5})]],
         size=15, spacing=1)

# 5 Lanes step by step
s = new_slide('Show what the top view buys us: lanes become vertical and parallel, so a column histogram '
              'and a straight-line RANSAC are enough.', 'Classical pipeline')
title(s, "In the bird's-eye view, lanes become two vertical lines", 'Same frame: the top view with candidate '
      'pixels (red), accepted pixels and the RANSAC fit (green)', 'Lane geometry')
picture(s, fig('gui_overlay_1.jpg'), 0.6, 2.15, 7.6, 4.28)
picture(s, fig('gui_bev_1.jpg'), 8.45, 2.15, 4.28, 4.28, crop=(0.06, 0, 0.06, 0))
text(s, 0.6, 6.5, 7.6, 0.3, 'Original view: fitted lanes mapped back with the inverse homography', size=12,
     color=MUTED)
text(s, 8.45, 6.5, 4.3, 0.3, 'Top view, 640x720, arbitrary scale', size=12, color=MUTED)

# 6 CNNs
s = new_slide('Two small CNNs written and trained by us (no pretrained weights). Explain the conv block once; '
              'the object CNN is the lane CNN with one more block and four outputs.', 'CNNs')
title(s, 'Two small CNNs, written and trained from scratch', 'Block = Conv 3x3 + BatchNorm + ReLU + MaxPool 2.  '
      'AdamW, lr 1e-3, cosine, 30 epochs, batch 128, 3 seeds', 'CNN')
blocks = [('64\u00B2\u00D73', 'input crop', 1.95, PANEL2), ('32\u00B2\u00D732', 'block 1', 1.7, BLUE),
          ('16\u00B2\u00D764', 'block 2', 1.45, BLUE), ('8\u00B2\u00D7128', 'block 3', 1.2, BLUE),
          ('4\u00B2\u00D7256', 'block 4', 0.95, BLUE), ('256', 'avg pool + dropout 0.3', 0.7, PANEL2),
          ('4', 'car / bus / moto / bg', 0.7, YELLOW)]
x0, yc = 0.75, 3.55
for i, (dim, lab, hh, col) in enumerate(blocks):
    ww = 1.25
    xx = x0 + i * 1.72
    r = rect(s, xx, yc - hh / 2, ww, hh, col, MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
    tf = r.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    rr = p.add_run()
    rr.text = dim
    rr.font.size = Pt(13)
    rr.font.bold = True
    rr.font.name = HEAD
    rr.font.color.rgb = BG if col in (YELLOW,) else TEXT
    text(s, xx - 0.2, yc + 1.05, ww + 0.4, 0.5, lab, size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
    if i < len(blocks) - 1:
        arrow(s, xx + ww + 0.04, yc, xx + 1.68, yc, color=DIM, width=1.5)
text(s, 0.75, 2.05, 6, 0.4, [[('ObjectCNN  ', {'bold': True, 'color': TEXT}),
                              ('389,924 parameters', {'color': YELLOW, 'bold': True})]], size=16)
for i, (nm, big, col, lines) in enumerate([
        ('LaneCNN', '93,601', GREEN, '32x32 top-view patch \u2192 3 blocks (32-64-128) \u2192 1 logit. '
         'Keep a patch if P(lane) > 0.95, then RANSAC.'),
        ('ObjectCNN', '389,924', BLUE, 'Cross-entropy with class weights. After training: val-tuned per-class '
         'logit bias (E5) and one temperature (E6).'),
        ('DenseMLP baseline', '6.36M', GREYBAR, 'Same crop flattened: 12,288 \u2192 512 \u2192 128 \u2192 4. '
         'Only for E2.')]):
    xx = 0.6 + i * 4.1
    card(s, xx, 5.0, 3.93, 1.75)
    text(s, xx + 0.25, 5.1, 3.5, 0.45, [[(nm + '  ', {'bold': True}), (big, {'color': col, 'bold': True})]],
         size=15)
    text(s, xx + 0.25, 5.5, 3.5, 1.2, lines, size=12, color=MUTED)

# 7 E1
s = new_slide('E1, required experiment 1: classical vs CNN-filtered candidates with the same RANSAC. The '
              'honest answer: the CNN helps a lot with a weak picker and not measurably with the final one.',
              'Experiments')
title(s, 'The lane CNN helps only when the picker is weak', 'E1: same RANSAC, 2,782 test frames, '
      'CNN minus classical with paired 95% bootstrap CIs', 'E1  \u00B7  lane CNN')
bar_chart(s, 0.6, 2.05, 5.5, 4.55, ['Nearest-centre picker', 'Prior picker (final)'],
          [('classical', (86.2, 14.1)), ('CNN-filtered', (77.0, 13.4))], [GREYBAR, GREEN],
          'Lane MAE (px), lower is better', number_format='0.0')
picture(s, fig('fig_cnn_fixed.jpg'), 6.45, 2.1, 6.28, 1.76, crop=(0, 0.0625, 0, 0))
text(s, 6.45, 4.02, 6.3, 0.3, 'Shadow frame: classical locks onto a seam (left); CNN-filtered finds the boundary',
     size=11, color=MUTED)
stat(s, 6.45, 4.45, 3.05, '\u22129.2 px', 'weak picker  [\u221211.2, \u22127.3]\nsignificant', accent=GREEN,
     h=1.45)
stat(s, 9.68, 4.45, 3.05, '\u22120.33 px', 'prior picker  [\u22120.83, +0.19]\nnot significant', accent=GREYBAR,
     h=1.45)
source(s, 'Filter removes 11.4% of false candidate pixels and 0.8% of true ones.  '
          'Patch CNN: precision 0.989, recall 0.905, AP 0.992.')

# 8 E1b + negatives
s = new_slide('Temporal smoothing is the biggest lane gain. Then the two negative results we kept: the '
              'lane-change tracker and Hough. Negative results are results.', 'Experiments')
title(s, 'Smoothing over the clip is the biggest lane gain', 'E1b: one Kalman filter per side over the 20 '
      'frames of a clip, scored on the labeled frame', 'E1b  \u00B7  temporal')
stat(s, 0.6, 2.1, 3.9, '13.4 \u2192 12.5 px', 'lane MAE, \u22121.55 px [\u22122.40, \u22120.66]', accent=GREEN)
stat(s, 4.72, 2.1, 3.9, '95.4 \u2192 98.5%', 'frames with a valid fit', accent=GREEN)
stat(s, 8.84, 2.1, 3.9, '21 of 57', 'wrong-boundary frames fixed', accent=GREEN)
text(s, 0.6, 3.95, 6, 0.35, 'WHAT DID NOT WORK, AND WE KEPT IT', size=11, bold=True, color=RED)
for i, (h_, b_) in enumerate([
        ('Curved lanes', 'quadratic model is worse, +0.57 px [+0.36, +0.79]; TuSimple is almost straight'),
        ('CNN under smoothing', 'adds nothing measurable: \u22120.17 px [\u22120.78, +0.70]'),
        ('E1c lane-change tracker', 'worse on the 29 lane-change frames (227 vs 153 px): validation had only 2'),
        ('E12 Hough vs RANSAC', 'Hough 2x faster, \u22120.59 px where both fit, but fails more: no overall winner')]):
    xx, yy = 0.6 + (i % 2) * 6.13, 4.4 + (i // 2) * 1.15
    card(s, xx, yy, 6.0, 1.0, fill=PANEL)
    rect(s, xx, yy + 0.2, 0.06, 0.6, RED)
    text(s, xx + 0.28, yy + 0.1, 5.6, 0.85, [[(h_, {'bold': True})], [(b_, {'color': MUTED, 'size': 12.5})]],
         size=14.5, spacing=1)

# 9 E2 E3 E5
s = new_slide('E2 and E3, required experiments 2 and 3, plus E5. Convolution shares weights and keeps the '
              'layout; the MLP must learn every pixel position separately.', 'Experiments')
title(s, 'A 390k-parameter CNN beats a 6.4M dense model', 'E2, E3, E5 on 7,731 BDD100K test crops, mean of 3 seeds',
      'E2 \u00B7 E3 \u00B7 E5  \u00B7  objects')
bar_chart(s, 0.6, 2.05, 7.3, 4.6, ['Dense MLP', 'CNN + aug', 'CNN no aug', 'Deployed'],
          [('macro-F1', (0.506, 0.765, 0.779, 0.830))], [BLUE], 'Macro-F1, higher is better', vmax=1.0, number_format='0.000',
          legend=False, label_size=14)
for i, (h_, b_, col) in enumerate([
        ('E2', 'CNN wins on every seed, McNemar p < 0.001; accuracy 0.886 vs 0.620', BLUE),
        ('E3', 'affine augmentation: no gain. Helped bus, hurt motorcycle', GREYBAR),
        ('E5', 'motorcycle was a precision problem (0.43). A val-tuned logit bias: F1 0.56 \u2192 0.68', YELLOW),
        ('Tried, worse', 'focal loss, balanced sampler', RED)]):
    yy = 2.1 + i * 1.12
    card(s, 8.2, yy, 4.53, 1.0)
    rect(s, 8.2, yy + 0.2, 0.06, 0.6, col)
    text(s, 8.45, yy + 0.1, 4.2, 0.85, [[(h_, {'bold': True})], [(b_, {'color': MUTED, 'size': 12.5})]],
         size=14.5, spacing=1)
source(s, 'Deployed = CNN without augmentation + logit bias; accuracy 0.909. Temperature (E6) changes scores, '
          'not labels.')

# 10 E4
s = new_slide('E4, required experiment 4. Inlier count alone cannot validate an alignment: we measure '
              'corner error against hand-marked corners.', 'Experiments')
title(s, 'Homography beats affine under perspective', 'E4: affine vs homography after SIFT + ratio test; '
      'success = corner error < 3% of the sign diagonal', 'E4  \u00B7  signs')
bar_chart(s, 0.6, 2.05, 7.3, 4.6, ['Mild tilt (synthetic)', 'Strong tilt (synthetic)', 'Real photos (23)'],
          [('affine', (0.32, 0.06, 0.44)), ('homography', (0.98, 0.50, 0.52))], [GREYBAR, YELLOW],
          'Success rate', vmax=1.1, label_size=13)
stat(s, 8.2, 2.1, 4.53, '14.2 vs 18.4 px', 'median corner error on real photos, homography vs affine')
stat(s, 8.2, 3.8, 4.53, '1 in 102', 'false matches for each model on real photos')
card(s, 8.2, 5.5, 4.53, 1.15, fill=PANEL2)
text(s, 8.42, 5.58, 4.2, 1.0, [[('Lesson  ', {'bold': True, 'color': YELLOW}),
                                ('affine often still reports many inliers with a large corner error. Real photos: '
                                 'p = 0.63, too few signs to be significant.', {'color': MUTED})]], size=13)

# 11 Examples: success and failure
s = new_slide('The brief asks for six visual examples including three failures. Chosen by a fixed rule, '
              'not by hand. Dots = labels, green = our fit.', 'Results')
title(s, 'Six test frames, three of them failures', 'Final lane method in green, labeled boundaries as dots; '
      'examples picked by a fixed rule', 'Visual results')
picture(s, fig('fig_examples.jpg'), 1.02, 2.05, 11.3, 11.3 * 810 / 1944, round_pct=1200)

# 12 Difficulty
s = new_slide('Difficulty dominates the error more than the method does. Temporal helps easy and moderate, '
              'not difficult (lane changes).', 'Results')
title(s, 'Difficulty, not the method, dominates the error', 'Levels fixed by rule before scoring', 'By difficulty')
bar_chart(s, 0.6, 2.0, 6.15, 4.7, ['Easy', 'Moderate', 'Difficult'],
          [('classical', (9.88, 17.25, 28.95)), ('CNN', (9.72, 16.15, 27.15)),
           ('CNN + temporal', (7.77, 14.88, 35.88))], [GREYBAR, GREEN, YELLOW], 'Lane MAE (px) by level',
          number_format='0.0', label_size=11)
bar_chart(s, 6.95, 2.0, 5.8, 4.7, ['Easy', 'Moderate', 'Difficult'],
          [('Dense', (0.522, 0.541, 0.472)), ('Deployed CNN', (0.859, 0.843, 0.811))], [GREYBAR, BLUE],
          'Object macro-F1 by level', vmax=1.0, label_size=11)
source(s, 'Night: the CNN loses valid lane frames (\u22120.028); night objects macro-F1 0.764 vs 0.851 by day.')

# 13 Video
s = new_slide('Video adds tracking, lane departure and optical flow. Motion tells camera from cars: road '
              'points follow one homography, vehicles do not.', 'Video')
title(s, 'In video, motion tells the camera from the cars', 'Tracking, lane departure (E7) and optical flow (E10)',
      'Video')
picture(s, fig('gui_video_150.jpg'), 0.6, 2.05, 6.35, 3.57)
picture(s, fig('fig_flow.jpg'), 0.6, 5.72, 3.1, 1.0, crop=(0, 0.3, 0, 0.25))
picture(s, fig('fig_flow.jpg'), 3.85, 5.72, 3.1, 1.0, crop=(0.5, 0.15, 0, 0.35))
for i, (big, lab, col) in enumerate([('6.1 \u2192 1.0%', 'label flips per track after our SORT-style tracker', BLUE),
                                     ('0.057 m', 'lane-offset error; departure warning F1 0.88', GREEN),
                                     ('19% vs 81%', 'points lost after 19 frames: LK flow vs one road homography', YELLOW),
                                     ('0.74 px', 'road residual after the road homography; +2.1 px inside vehicles',
                                      GREYBAR)]):
    stat(s, 7.2, 2.05 + i * 1.18, 5.53, big, lab, accent=col, h=1.06, big_size=22)

# 14 Grad-CAM and calibration
s = new_slide('Grad-CAM with our own hooks. The sanity check: maps change when weights are randomized. '
              'Calibration: scores now match accuracy.', 'CNN')
title(s, 'The object CNN looks at the right parts, mostly', 'Grad-CAM (E9) and calibration (E6)', 'Explainability')
picture(s, fig('fig_gradcam.jpg'), 0.6, 2.05, 12.13, 2.25)
text(s, 0.6, 4.37, 12.1, 0.3, 'Left: correct car, evidence on roof, lights and lower edge.  Right: night car called '
     'bus, evidence on light blobs.', size=12, color=MUTED)
stat(s, 0.6, 4.95, 3.9, '+0.051', 'insertion AUC vs a centre map [+0.040, +0.062]', accent=GREEN)
stat(s, 4.72, 4.95, 3.9, '\u22120.02', 'map correlation with random weights: sanity check passes', accent=BLUE)
stat(s, 8.84, 4.95, 3.9, '0.026 \u2192 0.013', 'calibration error (ECE) after bias + temperature')

# 15 Website section divider
s = new_slide('Now the website: everything we showed runs from one Gradio app, using the same pipeline code '
              'as main.py.', 'The website')
s.shapes.add_picture(hero(fig('ui_image_result.jpg'), 'hero_web.jpg', side='left', strength=0.95),
                     0, 0, prs.slide_width, prs.slide_height)
text(s, 0.7, 2.1, 6, 0.4, 'THE WEBSITE', size=13, bold=True, color=YELLOW)
text(s, 0.7, 2.55, 6.4, 1.8, 'Try it on any road photo or video', size=44, bold=True, font=PUNCH, spacing=0)
dashes(s, 0.74, 4.45, n=4, w=0.55)
text(s, 0.7, 4.75, 5.8, 1.5, 'A Gradio app (app.py) on top of the same pipeline code as the command line: what '
     'you see is what the experiments measured.', size=17, color=MUTED)

# 16 Website: image tab
s = new_slide('Walk through the Image tab with the numbers: drop a photo, pick how boxes are made, toggles, '
              'then the results and the tabs under them.', 'The website')
title(s, 'Image tab: drop a photo, everything runs on upload', 'Real screenshots of app.py', 'The website')
picture(s, fig('ui_image_input.jpg'), 0.6, 2.05, 6.2, 4.65, crop=(0.0, 0.1, 0.0, 0.0))
picture(s, fig('ui_image_tables.jpg'), 7.05, 2.05, 5.68, 2.95, crop=(0.0, 0.0, 0.0, 0.03))
for i, (h_, b_) in enumerate([('Toggles', 'lanes, objects, signs, CNN filter, gap to car ahead'),
                              ('Results', "overlay, bird's-eye view, box table, Grad-CAM, signs, timings")]):
    yy = 5.3
    xx = 7.05 + i * 2.9
    badge(s, xx, yy, i + 1, d=0.4)
    text(s, xx + 0.5, yy - 0.05, 2.35, 1.2, [[(h_, {'bold': True, 'size': 14})],
                                             [(b_, {'color': MUTED, 'size': 12})]], spacing=0)
for (bx, by, n) in [(0.75, 5.62, 1), (7.2, 2.2, 2)]:
    badge(s, bx, by, n, d=0.36)

# 17 Website: results + Grad-CAM
s = new_slide('The result view: distances only for the calibrated TuSimple camera; the gap label is optional. '
              'Clicking a row explains that box with Grad-CAM.', 'The website')
title(s, 'Results you can question: distances, gaps and Grad-CAM', 'Click any box row and the app shows what the '
      'CNN looked at', 'The website')
picture(s, fig('gui_overlay_1.jpg'), 0.6, 2.05, 7.25, 4.08)
picture(s, fig('ui_gradcam.jpg'), 8.1, 2.05, 4.63, 3.64, crop=(0.0, 0.0, 0.0, 0.2))
bullets(s, 0.6, 6.25, 12.2, 0.6, [('Optional gap:', '"36 m, gap 21 m" = bumper-to-bumper distance to the next '
                                   'vehicle ahead in the same lane, only within 50 m')], size=13)
text(s, 8.1, 5.78, 4.63, 0.4, 'Red = pixels that pushed the CNN toward "car"', size=12, color=MUTED)

# 18 Website: video tab
s = new_slide('Video tab: three built-in sample clips (traffic, lane changes, easy highway) so the demo never '
              'depends on an upload. Output: annotated mp4 and a tracks table.', 'The website')
title(s, 'Video tab: one click on a sample clip', 'Tracked vehicles with IDs, lane-departure offset and '
      'optional gaps; annotated mp4 + tracks table', 'The website')
picture(s, fig('ui_video_tab.jpg'), 0.6, 2.05, 8.1, 4.86, crop=(0.0, 0.1, 0.0, 0.0))
for i, (h_, b_) in enumerate([('Sample videos', 'Traffic, Lane changes, Easy highway: built in, one click'),
                              ('Tracking', 'IDs from our SORT-style tracker, class from our CNN'),
                              ('Lane departure', 'offset in metres on every frame, warning banner'),
                              ('Speed', 'about 115 ms per frame (8.7 fps) on a MacBook Air M3')]):
    yy = 2.1 + i * 1.2
    card(s, 8.95, yy, 3.78, 1.08)
    badge(s, 9.12, yy + 0.33, i + 1, d=0.38)
    text(s, 9.62, yy + 0.1, 3.0, 0.95, [[(h_, {'bold': True})], [(b_, {'color': MUTED, 'size': 11.5})]],
         size=14, spacing=1)

# 19 Limitations
s = new_slide('Limitations, each tied to a measured failure.', 'Limitations')
title(s, 'Where it breaks', 'Each limitation is measured, not guessed', 'Limitations')
picture(s, fig('fig_failure.jpg'), 0.6, 2.05, 6.6, 1.86, crop=(0, 0.0625, 0, 0))
text(s, 0.6, 4.1, 6.6, 0.6, 'Off-centre car: the prior picks the neighbouring boundaries (MAE > 600 px). '
     'Classical left, CNN right.', size=12, color=MUTED)
for i, (h_, b_) in enumerate([('One camera', 'geometry, prior and metres are calibrated for TuSimple'),
                              ('Lane changes', 'prior and gate keep the old lane; E1c did not fix it'),
                              ('Straight roads', 'only 8 curved test frames; quadratic model did not help'),
                              ('Heuristic tags', 'night/shadow/faded from image statistics; faded n = 13'),
                              ('Substitute labels', 'pseudo-label boxes, MUTCD sign art, 23 real signs'),
                              ('Night', 'one temperature over-softens night crops')]):
    xx, yy = 7.5 + (i % 2) * 2.65, 2.05 + (i // 2) * 1.55
    card(s, xx, yy, 2.55, 1.42)
    rect(s, xx + 0.2, yy + 0.2, 0.4, 0.06, RED)
    text(s, xx + 0.18, yy + 0.32, 2.25, 1.1, [[(h_, {'bold': True})], [(b_, {'color': MUTED, 'size': 11.5})]],
         size=13.5, spacing=1)
card(s, 0.6, 4.85, 6.6, 1.85, fill=PANEL2)
text(s, 0.85, 4.97, 6.2, 1.7, [[('What we learned  ', {'bold': True, 'color': YELLOW})],
                               [('A CNN helps most where the classical method is weak. Small fixes after training '
                                 '(bias, temperature, smoothing) gave our biggest gains, and a tuning split must '
                                 'contain the case you want to fix.', {'color': MUTED})]], size=14)

# 20 Team
s = new_slide('Each of us presents the area we were responsible for.', 'Team')
title(s, 'Team contributions', 'Five areas, one owner each; everyone reviewed the report and the results together',
      'Team')
TEAM = [('Mohamed Sameh', '23-101051', GREEN, 'Lane detection',
         'candidates and preprocessing, bird\u2019s-eye homography, RANSAC and Hough, lane CNN, temporal smoothing, '
         'lane-change tracker', 'E1, E1b, E1c, E12'),
        ('Hana Medhat', '23-101222', BLUE, 'Object classification',
         'object CNN, dense baseline, augmentation, class bias, calibration, distances', 'E2, E3, E5, E6, E8'),
        ('Yomna', '24-101459', YELLOW, 'GUI and explainability', 'Gradio app (image and video tabs), Grad-CAM', 'E9'),
        ('Jana Shaheen', '21-101165', RED, 'Traffic signs', 'sign data, SIFT matching, affine vs homography', 'E4'),
        ('Yousef Alaa', '23-101037', RGBColor(0xB3, 0x8B, 0xFA), 'Video and motion', 'vehicle tracking, lane departure, optical flow',
         'E7, E10')]
for i, (nm, sid, col, area, own, exps) in enumerate(TEAM):
    if i < 2:
        xx, yy, ww, hh = 0.6 + i * 6.17, 2.05, 5.96, 2.5
    else:
        xx, yy, ww, hh = 0.6 + (i - 2) * 4.11, 4.75, 3.91, 2.0
    card(s, xx, yy, ww, hh)
    rect(s, xx, yy, ww, 0.08, col)
    text(s, xx + 0.3, yy + 0.18, ww - 0.5, 0.45, [[(nm + '  ', {'bold': True, 'size': 19, 'font': HEAD}),
                                                  (sid, {'color': MUTED, 'size': 12})]])
    text(s, xx + 0.3, yy + 0.66, ww - 0.5, 0.35, area, size=14, bold=True, color=col)
    text(s, xx + 0.3, yy + 1.0, ww - 0.5, hh - 1.45, own, size=12.5, color=MUTED)
    text(s, xx + 0.3, yy + hh - 0.45, ww - 0.5, 0.35, [[('Experiments  ', {'bold': True, 'color': col}),
                                                       (exps, {})]], size=12)

# 21 Demo / close
s = new_slide('Switch to the live app: one photo example, one sample video with the gap box ticked.', None)
s.shapes.add_picture(hero(fig('gui_video_150.jpg'), 'hero_end.jpg', side='left', strength=0.97, crop_top=0.06),
                     0, 0, prs.slide_width, prs.slide_height)
text(s, 0.7, 1.7, 6, 0.4, 'LIVE DEMO', size=13, bold=True, color=YELLOW)
text(s, 0.7, 2.15, 6.5, 1.2, 'Thank you', size=60, bold=True, font=PUNCH)
dashes(s, 0.74, 3.45, n=4, w=0.55)
bullets(s, 0.7, 3.85, 6.2, 2.4, [('Photo:', 'lanes, vehicles, distances, signs, Grad-CAM'),
                                 ('Video:', 'sample clip, tracked vehicles, lane departure, gaps'),
                                 ('Code and weights:', 'github.com/joo156/road-scene-analyzer')], size=17)

prs.save(OUT)
print(OUT, len(prs.slides), 'slides')
