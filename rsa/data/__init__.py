"""Dataset readers, label geometry, splits and cached training arrays (owner D).

Everything here runs once in `main.py prep`; training only reads the `.npz` caches. One module per dataset, plus
the shared parts; this file re-exports every name, so `from rsa import data; data.letterbox_crop(...)` works as
before the split:

- tusimple.py  TuSimple labels, ego-lane ground truth, lane-patch prep
- bdd100k.py   BDD100K labels, object-crop prep
- flir.py      Teledyne FLIR ADAS v2 thermal frames (E13)
- crops.py     32x32 lane patches (top view) and 64x64 letterboxed object crops
- splits.py    grouped train / val / test splits and the split files
- tags.py      difficulty tags (easy, shadow, night, faded, occluded)
- common.py    .npz cache I/O and the process pool of the prep

Coordinate frames used below:
- image frame: original TuSimple/BDD pixels, origin top-left, x right, y down.
- top view: the bird's-eye image produced by `H_road` (image -> top view), size `topview_wh`.

Failure is a value: per-image work returns a status and the prep functions count failures
instead of raising, so one corrupt JPEG never stops a multi-hour prep run.
"""
from __future__ import annotations

from .common import (  # noqa: F401
    load_npz, save_npz, SPLIT_NAMES, _image_seed, _pool, _run_jobs,
)
from .tags import (  # noqa: F401
    difficulty_tag, FADED_FRAC, load_tag_overrides, NIGHT_MEDIAN_GRAY, SHADOW_FRAC, SHADOW_REL, tag_stats, TAGS,
)
from .splits import (  # noqa: F401
    make_splits, read_splits, tusimple_groups, write_splits, _group_split, _natural_key,
)
from .crops import (  # noqa: F401
    HARD_BG_CATEGORIES, KIND_BG, KIND_HARD_BG, KIND_POS, lane_patches, letterbox_crop, object_crops, _cell_labels,
    _cells, _intersection, _iou, _lane_patches_impl, _object_crops_impl, _sample_background_boxes, _tophat_bright,
    _warp_to_top,
)
from .tusimple import (  # noqa: F401
    clip_frame_paths, CLIP_FRAMES, ego_ground_truth, ego_lanes, prep_tusimple, rasterize_lanes, read_tusimple,
    TUSIMPLE_ABSENT, _lane_x_at, _load_camera_h, _tusimple_job, _valid_runs,
)
from .bdd100k import (  # noqa: F401
    BDD_COLUMNS, prep_bdd, read_bdd, _bdd_job, _bdd_rows, _bdd_split, _load_bdd_frames,
)
from .flir import (  # noqa: F401
    apply_class_cap, DAYNIGHT_KEYS, daynight_value, FLIR_BOX_COLUMNS, flir_check_groups, flir_daynight_from_index,
    FLIR_FOLDERS, FLIR_IMAGE_COLUMNS, flir_make_splits, FLIR_NAME_MAP, FLIR_PROTECT, FLIR_SPLITS, flir_video_frame,
    FLIR_VIDEO_RE, prep_flir, read_flir_split, read_thermal_bgr, _flir_job, _flir_split,
)
