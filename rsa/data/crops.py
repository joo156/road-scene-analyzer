"""Training arrays cut from images: 32x32 lane patches in the top view and 64x64 letterboxed object crops.

Coordinate frames: image frame = original pixels, origin top-left, x right, y down; top view = the bird's-eye
image produced by `H_road` (image -> top view), size `topview_wh`.
"""
from __future__ import annotations

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


# --------------------------------------------------------------------------------------
# Lane patches (top view)
# --------------------------------------------------------------------------------------

def _cells(arr2d: np.ndarray, size: int, stride: int) -> np.ndarray:
    """(gh, gw, size, size) strided view of all size x size cells (no copy)."""
    return sliding_window_view(arr2d, (size, size))[::stride, ::stride]


def _tophat_bright(gray: np.ndarray, cfg: dict) -> np.ndarray:
    """Bright thin structures (markings) via white top-hat: image minus its opening.

    The opening with a kernel wider than a marking removes the marking but keeps the road, so the
    difference is large only on thin bright paint, independent of overall illumination.
    """
    k = int(cfg['lane']['tophat']['ksize'])
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return th > int(cfg['lane']['tophat']['thresh'])


def _warp_to_top(image, label_mask, H_road, topview_wh):
    """Warp image (linear), label mask (nearest, stays binary) and a ones mask to the top view."""
    w, h = int(topview_wh[0]), int(topview_wh[1])
    top_img = cv2.warpPerspective(image, H_road, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    top_lab = cv2.warpPerspective(label_mask, H_road, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ones = np.full(image.shape[:2], 255, np.uint8)
    valid = cv2.warpPerspective(ones, H_road, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return top_img, top_lab, valid


def _cell_labels(top_img, top_lab, valid, cfg) -> dict:
    """Per-cell bookkeeping on the top view grid.

    Output dict of (gh, gw) arrays: 'pos' (bool), 'neg' (bool), 'neg_ambiguous' (bool),
    'edges' (Canny pixel count), plus 'size' and 'stride'. A cell on the label line but without enough marking pixels is
    neither positive nor negative: that is a dash gap (TuSimple lines run through gaps), and
    training on it as either class would teach the CNN a label artifact.
    """
    size = int(cfg['lane']['patch']['size'])
    stride = int(cfg['patches']['stride'])
    k = int(cfg['patches']['min_marking_pixels'])
    thick = int(cfg['patches']['label_thickness'])
    gray = cv2.cvtColor(top_img, cv2.COLOR_BGR2GRAY)
    bright = _tophat_bright(gray, cfg)
    lab = top_lab > 0
    # Marking pixels must lie on (or within a few px of) the label line: TuSimple points are a
    # few px off the paint, and an unrelated bright blob next to the line must not make it positive.
    near = cv2.dilate(lab.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # Negatives keep a wider margin so a negative patch never contains a slice of a labeled line.
    far_k = np.ones((2 * thick + 1, 2 * thick + 1), np.uint8)
    band = cv2.dilate(lab.astype(np.uint8), far_k) > 0
    # Canny on a lightly blurred image so JPEG noise does not count as "hard"; edges at the
    # border of the valid region are artifacts of the warp, so mask them with an eroded valid map.
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), int(cfg['lane']['canny']['low']),
                      int(cfg['lane']['canny']['high'])) > 0
    valid_b = valid > 0
    edges &= cv2.erode(valid_b.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    full = _cells(valid_b, size, stride).all(axis=(-2, -1))   # skip cells touching the black border
    on_line = _cells(lab, size, stride).any(axis=(-2, -1))
    n_mark = _cells(bright & near, size, stride).sum(axis=(-2, -1))
    in_band = _cells(band, size, stride).any(axis=(-2, -1))
    pos = full & on_line & (n_mark >= k)
    # An off-line cell with lots of bright thin paint most likely holds a marking the annotator did
    # not label (TuSimple labels at most ~5 lanes). Calling it "not lane" would be label noise, so
    # such cells are dropped and counted; hard negatives then come from edges WITHOUT strong paint
    # (shadow borders, cracks, vehicle edges), which is the clutter the filter must learn to reject.
    # Top-hat with a horizontal 1 x ksize line: it only responds to paint that is NARROW IN x, i.e.
    # roughly vertical stripes in the top view (where lanes are vertical). A sunlit strip between
    # two shadow bands is wide in x, gives no response, and so stays available as a hard negative.
    kk = int(cfg['lane']['tophat']['ksize'])
    th_x = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kk, 1)))
    n_bright = _cells(th_x > int(cfg['lane']['tophat']['thresh']), size, stride).sum(axis=(-2, -1))
    off_line = full & ~in_band
    ambiguous = off_line & (n_bright >= 2 * k)
    neg = off_line & ~ambiguous
    return {'pos': pos, 'neg': neg, 'neg_ambiguous': ambiguous, 'edges': _cells(edges, size, stride).sum(axis=(-2, -1)),
            'size': size, 'stride': stride}


def _lane_patches_impl(image, label_mask, H_road, topview_wh, cfg, rng):
    """lane_patches plus the intermediate top views (used for tagging in prep)."""
    top_img, top_lab, valid = _warp_to_top(image, label_mask, H_road, topview_wh)
    c = _cell_labels(top_img, top_lab, valid, cfg)
    size, stride = c['size'], c['stride']

    pos_idx = np.argwhere(c['pos'])
    max_pos = int(cfg['patches']['max_pos_per_image'])
    if len(pos_idx) > max_pos:      # cap: bounds cache size and keeps lane-dense frames from dominating
        pos_idx = pos_idx[np.sort(rng.choice(len(pos_idx), max_pos, replace=False))]
    neg_idx = np.argwhere(c['neg'])
    n_neg = min(int(cfg['patches']['neg_per_image']), len(neg_idx))
    n_hard = int(round(float(cfg['patches']['hard_neg_frac']) * n_neg))
    e = c['edges'][neg_idx[:, 0], neg_idx[:, 1]] if len(neg_idx) else np.zeros(0)
    # Hard negatives = highest Canny response (shadow borders, cracks, car edges): the clutter the
    # classical candidate step lets through. Random tie-break so flat images do not bias to one corner.
    order = np.lexsort((rng.random(len(neg_idx)), -e))
    hard_sel = [i for i in order[:n_hard] if e[i] > 0]
    rest = np.setdiff1d(np.arange(len(neg_idx)), hard_sel)
    easy_sel = rng.choice(rest, size=min(n_neg - len(hard_sel), len(rest)), replace=False) \
        if len(rest) else np.zeros(0, int)
    neg_pick = np.concatenate([np.asarray(hard_sel, int), np.asarray(easy_sel, int)])

    cells_rc = np.concatenate([pos_idx, neg_idx[neg_pick]]) if len(neg_pick) else pos_idx
    labels = np.concatenate([np.ones(len(pos_idx), np.int64), np.zeros(len(neg_pick), np.int64)])
    hard = np.concatenate([np.zeros(len(pos_idx), np.uint8), np.ones(len(hard_sel), np.uint8),
                           np.zeros(len(neg_pick) - len(hard_sel), np.uint8)])
    win = sliding_window_view(top_img, (size, size), axis=(0, 1))[::stride, ::stride]
    if len(cells_rc):
        x = np.ascontiguousarray(win[cells_rc[:, 0], cells_rc[:, 1]].transpose(0, 2, 3, 1))
    else:
        x = np.zeros((0, size, size, 3), np.uint8)
    return x, labels, hard, {'top_img': top_img, 'top_lab': top_lab, 'valid': valid,
                             'neg_ambiguous': int(c['neg_ambiguous'].sum())}


def lane_patches(image, label_mask, H_road, topview_wh, cfg, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cut labeled 32x32 lane / non-lane patches from the top view of one TuSimple frame.

    Inputs: image BGR (image frame), label_mask uint8 0/255 from `rasterize_lanes` (image frame),
    H_road (image -> top view), topview_wh (w, h), cfg (keys lane.patch.size, lane.tophat,
    lane.canny, patches.*), rng (np.random.Generator).
    Output: x (N, 32, 32, 3) uint8 top-view BGR, y (N,) int64 {0, 1}, hard (N,) uint8 (1 = hard
    negative). Positives come first. Cells: sliding_window_view with stride patches.stride; only
    cells fully inside the warped image area are used.
    Positive: on the label line AND >= patches.min_marking_pixels (k) top-hat bright pixels on the
    line, at most patches.max_pos_per_image per frame (random subset). Negative: away from every
    labeled line and with < 2k bright pixels (else probably an unlabeled marking: dropped);
    patches.hard_neg_frac of them by top Canny count.
    """
    x, y, hard, _ = _lane_patches_impl(image, label_mask, H_road, topview_wh, cfg, rng)
    return x, y, hard


def letterbox_crop(image, x, y, w, h, size=64, pad=0.10) -> np.ndarray:
    """Crop a box with context and letterbox it to size x size without distorting aspect.

    Inputs: image BGR (image frame), box x, y, w, h (top-left + size, px), output size, pad
    (fraction of w and h added on each side for context).
    Output: (size, size, 3) uint8. The padded box is resized so its longer side = size and centered;
    the bars and any part of the padded box outside the image are ZEROS (black). Why zeros and not
    border replicate: replicate smears edge pixels into stripes that look like texture (and, at the
    image border, like a vehicle continuing), while a constant bar carries no fake content and is
    identical at train and inference time. The bar shape also leaks box aspect, which is a fair cue
    (bus vs motorcycle) available at inference too. Degenerate boxes give an all-zero crop.
    """
    out = np.zeros((size, size, 3), np.uint8)
    if not all(np.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return out
    x0, y0 = int(np.floor(x - pad * w)), int(np.floor(y - pad * h))
    x1, y1 = int(np.ceil(x + w + pad * w)), int(np.ceil(y + h + pad * h))
    pw, ph = x1 - x0, y1 - y0
    H, W = image.shape[:2]
    canvas = np.zeros((ph, pw, 3), np.uint8)
    ix0, iy0, ix1, iy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if ix1 <= ix0 or iy1 <= iy0:
        return out
    canvas[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = image[iy0:iy1, ix0:ix1]
    scale = size / max(pw, ph)
    nw, nh = max(1, int(round(pw * scale))), max(1, int(round(ph * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR   # AREA avoids aliasing on shrink
    small = cv2.resize(canvas, (nw, nh), interpolation=interp)
    ox, oy = (size - nw) // 2, (size - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = small
    return out


def _intersection(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Intersection area of one (x, y, w, h) box with (N, 4) boxes."""
    ax1, ay1, ax2, ay2 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    bx1, by1 = boxes[:, 0], boxes[:, 1]
    bx2, by2 = bx1 + boxes[:, 2], by1 + boxes[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    return iw * ih


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one (x, y, w, h) box against (N, 4) boxes."""
    if len(boxes) == 0:
        return np.zeros(0)
    ax1, ay1, ax2, ay2 = box[0], box[1], box[0] + box[2], box[1] + box[3]
    bx1, by1 = boxes[:, 0], boxes[:, 1]
    bx2, by2 = bx1 + boxes[:, 2], by1 + boxes[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    union = box[2] * box[3] + boxes[:, 2] * boxes[:, 3] - inter
    return inter / np.maximum(union, 1e-9)


def _sample_background_boxes(all_boxes: np.ndarray, img_wh, n, min_side, pad, rng,
                             max_iou=0.1, tries=100) -> np.ndarray:
    """Sample up to n (x, y, w, h) boxes whose PADDED extent has IoU < max_iou with every box.

    all_boxes must include every vehicle-like labeled object of the frame (dropped classes too)
    so that a "background" crop is not secretly a truck or rider. Short side is log-uniform in
    [min_side, min(W, H) / 3] (box sizes are roughly log-distributed), aspect in [0.5, 2].
    """
    W, H = img_wh
    hi = max(min_side + 1, min(W, H) / 3)
    out = []
    for _ in range(tries):
        if len(out) >= n:
            break
        s = float(np.exp(rng.uniform(np.log(min_side), np.log(hi))))
        ar = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        w, h = (s * ar, s) if ar >= 1 else (s, s / ar)
        if w >= W or h >= H:
            continue
        x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
        padded = np.array([x - pad * w, y - pad * h, w * (1 + 2 * pad), h * (1 + 2 * pad)])
        if np.all(_iou(padded, all_boxes) < max_iou):
            out.append([x, y, w, h])
    return np.asarray(out, np.float64).reshape(-1, 4)


# Signs and lights are not vehicles but share their scale and strong edges: ideal hard negatives.
# Every other labeled category (car, bus, motorcycle, truck, bicycle, rider, train, other vehicle,
# pedestrian, ...) is excluded from background so a "background" crop is never secretly a vehicle.
HARD_BG_CATEGORIES = ('traffic sign', 'traffic light')
KIND_POS, KIND_HARD_BG, KIND_BG = 0, 1, 2


def _object_crops_impl(image, boxes_df, cfg, rng):
    """object_crops plus per crop: source row in boxes_df (-1 for random background) and kind
    (KIND_POS, KIND_HARD_BG, KIND_BG)."""
    oc = cfg['object']
    classes, size, pad = list(oc['classes']), int(oc['crop']), float(oc['pad'])
    min_side = float(oc['min_short_side'])
    df = boxes_df.reset_index(drop=True)
    big = np.minimum(df['width'], df['height']) >= min_side
    is_pos = df['label'].isin(classes[1:]) & big
    if 'use' in df.columns:        # prep marks the rows that survived the car cap
        is_pos &= df['use'].astype(bool)
    is_hard = (df['label'].isin(HARD_BG_CATEGORIES) & big).to_numpy()
    excl = df.loc[~df['label'].isin(HARD_BG_CATEGORIES), ['x', 'y', 'width', 'height']]
    excl = excl.to_numpy(np.float64)
    crops, labels, rows, kinds = [], [], [], []

    def add(box, label, row, kind):
        crops.append(letterbox_crop(image, *box, size=size, pad=pad))
        labels.append(label)
        rows.append(row)
        kinds.append(kind)

    for i in np.flatnonzero(is_pos.to_numpy()):
        r = df.iloc[i]
        add((r['x'], r['y'], r['width'], r['height']), classes.index(r['label']), i, KIND_POS)
    # Hard background: padded sign/light boxes. IoU is the wrong test here: a small sign in front of
    # a bus has tiny IoU with the bus but its crop is mostly bus. So require that vehicle-like
    # boxes cover < 10% of the padded crop area.
    hard_rows = rng.permutation(np.flatnonzero(is_hard))
    n_hard = 0
    for i in hard_rows:
        if n_hard >= int(oc['hard_bg_per_image']):
            break
        r = df.iloc[i]
        box = (r['x'], r['y'], r['width'], r['height'])
        padded = np.array([box[0] - pad * box[2], box[1] - pad * box[3],
                           box[2] * (1 + 2 * pad), box[3] * (1 + 2 * pad)])
        covered = _intersection(padded, excl).sum() / max(padded[2] * padded[3], 1e-9) \
            if len(excl) else 0.0
        if covered < 0.1:
            add(box, 0, i, KIND_HARD_BG)
            n_hard += 1
    H, W = image.shape[:2]
    for bb in _sample_background_boxes(excl, (W, H), int(oc['background_per_image']),
                                       min_side, pad, rng):
        add(tuple(bb), 0, -1, KIND_BG)
    x = np.stack(crops) if crops else np.zeros((0, size, size, 3), np.uint8)
    return x, np.asarray(labels, np.int64), np.asarray(rows, np.int64), np.asarray(kinds, np.int64)


def object_crops(image, boxes_df, cfg, rng) -> tuple[np.ndarray, np.ndarray]:
    """Letterboxed object crops and background crops for one image.

    Inputs: image BGR; boxes_df = ALL boxes of this image (every category, from
    read_bdd(keep=None)) with columns x, y, width, height, label and optionally a bool 'use'
    column (rows with use=False are not cropped but still block background sampling);
    cfg keys object.classes, crop, pad, min_short_side, background_per_image, hard_bg_per_image;
    rng. Output: crops (N, 64, 64, 3) uint8, labels (N,) int64 in CLASSES order, in this order:
    1) positives: kept classes with short side >= min_short_side;
    2) up to hard_bg_per_image HARD background crops centered on traffic sign / traffic light
       boxes (same padding, letterbox and min size rule; skipped if vehicle-like boxes cover
       >= 10% of the padded crop);
    3) background_per_image random crops whose padded box has IoU < 0.1 with every non-sign,
       non-light box. Partly visible vehicles are never used as background (ambiguous label).
    """
    x, y, _, _ = _object_crops_impl(image, boxes_df, cfg, rng)
    return x, y
