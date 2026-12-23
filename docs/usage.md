# Usage: command line, data, training and Kaggle

Everything here runs from the project root with `.venv/bin/python` (or an activated venv). The GUI is described in the README (Features). Steps marked **[needs data]** only work after the datasets are downloaded (section 2).

## 1. Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt                     # Intel Mac: add -c requirements-intel-mac.txt
.venv/bin/python -m pytest tests -q          # 451 tests, no datasets needed
```

Run every command from the project root with `.venv/bin/python` (or activate the venv).
On Apple Silicon set `export PYTORCH_ENABLE_MPS_FALLBACK=1` before training.

Intel (x86_64) Mac: PyTorch 2.2.2 is the last release with Intel macOS wheels, so install with the constraints file, which pins `torch==2.2.2`, `torchvision==0.17.2` and `numpy<2`:

```bash
.venv/bin/pip install -r requirements.txt -r requirements-gui.txt -c requirements-intel-mac.txt
```

## 2. Data (download once, not committed)

| Dataset | Put it in | What is needed |
|---|---|---|
| TuSimple lane detection | `data/tusimple/` | `clips/`, `label_data_0313.json`, `label_data_0531.json`, `label_data_0601.json`, `test_label.json` (test clips under the same root) |
| BDD100K | `data/bdd100k/` | 100K images in `images/100k/{train,val}` and detection labels `labels/det_20/det_train.json`, `det_val.json` |
| CULane (optional) | `data/culane/` | test part only, plus the test category lists (night, shadow, ...) for difficulty tags |
| Teledyne FLIR ADAS v2 (E13, thermal) | `data/flir/FLIR_ADAS_v2/` (or on Kaggle, see `tools/kaggle/README.md`) | `images_thermal_train/`, `images_thermal_val/`, `video_thermal_test/`, each with `coco.json` (+ `index.json`) and `data/*.jpg` |
| Own reference signs | `annotations/ref_signs/` | 5 to 10 frontal photos of textured signs (jpg/png) |
| Own TuSimple boxes | `annotations/tusimple_boxes.csv` | `image_id,x,y,width,height,label` on about 50 TuSimple test images |

Paths are set in the `paths:` block of each config. The GUI examples taken from these datasets are already in the
repository (`samples/road_*.jpg`, `samples/video_*.mp4`, `data/flir_samples/`), so the app needs none of the datasets.

## 3. Prepare splits and caches **[needs data]**

```bash
python main.py prep                     # both datasets; --which tusimple | bdd for one
```

Writes fixed split lists to `splits/` (grouped by clip / video, seed 0, committed) and
`cache/lane_patches_{train,val,test}.npz`, `cache/object_crops_{train,val,test}.npz`.
Splits are made before any cropping, so no source image appears in two splits.

The road homography uses 4 points picked once per camera. To re-pick them on a real frame:

```bash
python main.py pick-points data/tusimple/clips/0313-1/6040/20.jpg --out configs/camera_tusimple.yaml
```

Click top-left, top-right, bottom-right, bottom-left road points (needs a GUI matplotlib backend).

## 4. Train **[needs data]**

```bash
python main.py train configs/E1.yaml --model lane_cnn --seed 0       # -> runs/lane_cnn_s0/
python main.py train configs/E2.yaml --model object_cnn --seed 0     # -> runs/object_cnn_aug_s0/
python main.py train configs/E2.yaml --model dense --seed 0          # -> runs/dense_aug_s0/
```

Each run folder holds `best.pt` (best validation macro-F1), `curves.csv`, `curves.png`,
`config.yaml` and `meta.json` (seed, git commit, hardware, class counts). An existing run with
the same settings is reused; one with different settings stops with an error instead of being
silently reused. To skip training, use the deployed weights that come with the repository (section 14).

## 5. Predict on your own images

```bash
python main.py predict --config configs/demo.yaml \
    --images path/to/images_or_folder --boxes boxes.csv --out runs/predict_x \
    [--lane-weights runs/lane_cnn_s0/best.pt] [--object-weights runs/object_cnn_noaug_s0/best.pt] \
    [--refs annotations/ref_signs] [--stub]
```

`boxes.csv` has columns `image_id,x,y,width,height` (original image px, origin top-left).
`image_id` may be the file name, the file stem, or the path relative to the `--images` folder.
Without weights, `--stub` uses the dummy seams (all-ones patch scorer, constant `car` classifier),
so the pipeline runs end to end before any model is trained.

## 6. One-command end-to-end example

```bash
python main.py demo            # trained weights from runs/ (see section 14)
python main.py demo --stub     # dummy seams: works without any trained weights
```

Runs `predict` with `configs/demo.yaml` on the images in `samples/` with `samples/boxes.csv`,
writing to `runs/demo/`. `--stub` forces the dummy seams (all-ones patch scorer, constant `car`
classifier). Sign references for the demo come from `annotations/ref_signs/demo`.

The 3 sample images are real TuSimple test frames with boxes drawn by eye, included in the repository (see
`samples/README.md`). `python tools/demo/make_samples.py` can replace them with synthetic placeholders
(`git checkout samples/` restores the real files); `demo` without images stops with a message that says this and how
to run `predict` on your own folder.

## 7. Validation tuning and preprocessing comparison **[needs data]**

The test split is used once. Thresholds are chosen on the TuSimple validation split first:

```bash
python main.py exp-preproc configs/E1.yaml   # gray/hsv x gaussian/bilateral -> runs/E1_preproc/metrics.md
python main.py tune configs/E1.yaml          # -> runs/E1/tuned.yaml, prints lines to paste into configs
```

* `exp-preproc`: candidate pixel precision and recall in the top view against the warped label
  (pooled over images; `recall_marking` ignores dash-gap label pixels) plus classical lane MAE and
  valid fraction. Copy the chosen `lane.color` / `lane.filter` into the configs.
* `tune`: step 1 grid over `lane.fit.residual_threshold` x `lane.fit.min_inliers` on the classical
  arm (shared by both E1 arms); step 2 grid over `lane.patch.threshold` for the CNN arm.
  Rule: lowest `mae_valid` among settings whose valid fraction is within 0.02 of the best valid
  fraction (so a strict setting cannot win by giving up on hard images); ties keep the earlier
  (default) grid entry. Paste the printed values into every config.
* `exp configs/E1.yaml` refuses to run on test when `runs/E1/tuned.yaml` is missing or the config
  differs from it; `--allow-untuned` overrides this and marks the result `UNTUNED`.

## 8. Experiments **[needs data]**

```bash
python main.py exp configs/E1.yaml   # classical vs CNN-filtered lane candidates (lane.patch_filter)
python main.py exp configs/E2.yaml   # dense MLP vs object CNN (train.object.model), 3 seeds
python main.py exp configs/E3.yaml   # object CNN without vs with affine augmentation, 3 seeds
python main.py exp configs/E4.yaml   # affine vs homography sign matching, mild vs strong warps
```

Further experiments (same command, one config each; results in [results.md](results.md)):

```bash
python main.py exp configs/E1b.yaml  # curved lanes and Kalman smoothing over the clip (final lane method)
python main.py exp configs/E1c.yaml  # lane-change tracker options (negative result)
python main.py exp configs/E5.yaml   # val-tuned logit bias for motorcycle and bus
python main.py exp configs/E6.yaml   # temperature scaling (calibration)
python main.py exp configs/E7.yaml   # lane-departure warning
python main.py exp configs/E8.yaml   # distance from the ground-plane homography
python main.py exp configs/E9.yaml   # Grad-CAM checks
python main.py exp configs/E10.yaml  # optical flow (synthetic ground truth, real clips, labeled points)
python main.py exp configs/E11.yaml  # own phone videos (needs annotations/own_lanes)
python main.py exp configs/E12.yaml  # Hough vs RANSAC line fitting (optional comparison)
python main.py prep --which flir     # E13 data: splits/flir_*.txt, cache/thermal_crops_*.npz (FLIR ADAS v2)
python main.py exp configs/E13.yaml  # thermal object classes: from scratch vs fine-tuned from the BDD RGB CNN, 3 seeds
```

E13 trains on a Kaggle GPU: `python tools/kaggle/driver.py all` (steps and time in `tools/kaggle/README.md`).
On your own GPU machine, without Kaggle: download the dataset with
`kaggle datasets download samdazel/teledyne-flir-adas-thermal-dataset-v2 -p data/flir --unzip` (it must end up in
`data/flir/FLIR_ADAS_v2/`), keep `runs/object_cnn_noaug_s0/best.pt` (the RGB object CNN, included in the repository;
the fine-tune arm starts from it), then run the two E13 commands above. Move old `runs/thermal_*` folders away to retrain.
Classes background / person / bicycle / car; splits grouped by video (train / val from `images_thermal_train`
videos, test = the official `video_thermal_test`, second test = `images_thermal_val`); the RGB BDD model applied
unchanged to the thermal crops gives the domain-gap row (background and car only). Inference helpers for thermal
frames (gray to 3 channels, colour map for display, classifier loader) are in `rsa/thermal.py`.

Each config is one complete file. The single changed factor is listed under `arms:`; all other
keys are identical between arms. Each experiment trains what is missing, evaluates on the fixed
test split, and writes `runs/<E>/metrics.json` and `runs/<E>/metrics.md`:

* E1: lane MAE (px at the 8 eval rows) and valid fraction per arm, paired per-image difference
  with 95% BCa bootstrap CI, per-tag table, share of false candidate pixels removed by the filter,
  runtime per stage. Per-image rows in `runs/E1/per_image.csv`.
* E2, E3: accuracy, macro-F1, per-class F1 as mean +- std over seeds 0, 1, 2; confusion matrices;
  learning curves in each run folder; a domain-transfer row on `annotations/tusimple_boxes.csv`
  (skipped, and said so, while that file does not exist).
* E4: synthetic warps with exact ground truth: success (matched and corner error / true sign
  diagonal < `sign.success_norm`), success at several normalized thresholds, corner error, inliers
  per model and strength, paired homography minus affine differences with CI
  (`runs/E4/trials.csv`). With `annotations/sign_corners.json` (format in
  `annotations/ref_signs/README.md`) also the real-photo success rate, normalized corner error and
  false positives per model (`runs/E4/real_trials.csv`).

Scoring predictions against hand-labeled boxes (domain transfer row):

```bash
python main.py evaluate --pred runs/predict_x/predictions.csv --gt annotations/tusimple_boxes.csv
```

Failed or unclassified boxes count as wrong; nothing is dropped.

## 9. Video from the command line

```bash
python main.py video <clip.mp4 | frame folder> --out runs/video/out.mp4 \
    [--config configs/E7.yaml] [--every 5] [--max-frames N] [--proposer detector|sliding]
python main.py video-stats [--config configs/E7.yaml]   # proxy tracking stats (rule-chosen test clips) and runtime table
```

`video` runs `rsa.video.run_video`: lanes with the temporal tracker, the lane-departure readout, vehicle proposals every N frames classified by our CNN, SORT-style tracking. It writes the annotated mp4 (moved to fast-start by `rsa.mp4_faststart`, so a browser plays it at once) plus `<stem>_tracks.csv`, `<stem>_frames.csv` and `<stem>_summary.json` next to it. Trained weights are needed (section 14).

## 10. Output files (per image, in the `--out` folder)

TuSimple ids contain slashes (`clips/0313-1/6040/20.jpg`); file names replace them with `_`
and drop the extension (`clips_0313-1_6040_20_overlay.png`).

| File | Content |
|---|---|
| `{id}_overlay.png` | original image with fitted lane boundaries (green), each supplied box with its predicted class and score beside it, the projected outline of every matched sign (magenta), and a red status line when lanes are `insufficient_evidence` or failed |
| `{id}_topview.png` | rectified road (bird's-eye view, arbitrary scale) with candidate pixels tinted red and fitted lane lines in green |
| `{id}_geometry.json` | `H_road` (direction `image_px -> topview_px`), `H_inv`, camera src/dst points and top-view size, lane parameters (`x = a*y + b in topview px`), lane status, lane x at the eval rows in original px, sign results (`H_ref_to_img`, direction `reference_px -> image_px`, projected corners, inliers, status), per-path status and errors, per-stage timings in ms, image resolution |
| `predictions.csv` | one row per input box, input order and values preserved: `image_id,x,y,width,height,predicted_class,score,status` |
| `summary.csv` | per image lane status, box counts, errors and stage timings |

Box `status`: `processed` (classified), `not_classified` (no classifier loaded), `failed` (box
degenerate or fully outside the image, image unreadable, or the classifier raised). Failed rows
are kept with an empty `predicted_class`. Ground-truth labels are never written to outputs.

## 11. Coordinate conventions

* Original image pixels, origin top-left, x right, y down: boxes, overlays, lane metric, sign corners.
* Top-view pixels: lane fitting and patches. The scale is arbitrary (no physical measurements),
  so lane parameters are not in meters.
* Reference-sign pixels: SIFT reference images only.
* Every homography name states its direction: `H_road` image to top view, `H_inv` top view to
  image, `H_ref_to_img` reference to scene image. All 3x3 float64.
* Lanes are modeled as `x = a*y + b` in the top view because lanes are near-vertical there.

## 12. Reproducibility

* Seeds are set for `random`, `numpy` and `torch` (`rsa.training.set_seed`) and recorded in every run.
* Split files in `splits/` are fixed and committed; the test split is used once per final run.
* Thresholds are tuned on validation only (`main.py tune`, `runs/E1/tuned.yaml`) and written back
  into `configs/`; E1 checks that the config matches before touching the test split.
* MPS kernels are not bit-exact, so classifier comparisons report mean +- std over 3 seeds.
* Every number in a report table comes from `runs/<E>/metrics.json`, produced by one config.
* Machine-readable predictions are committed: `runs/<E>/per_image.csv` (lane fits per test frame),
  `runs/challenges/object_predictions.csv` (object CNN per test crop), `runs/demo/predictions.csv`,
  plus every tuning grid (`runs/<E>/tune_*.csv`) and the tuned values (`runs/<E>/tuned.yaml`).
* `requirements.txt` lists the packages; regenerate pinned versions with `pip freeze`.

## 13. Tests

```bash
.venv/bin/python -m pytest tests -q          # all 451 tests (about 6 min)
.venv/bin/python -m pytest tests/unit -q     # without the GUI tests
.venv/bin/python -m pytest tests/gui -q      # GUI handlers (gradio imported, nothing launched)
```

`tests/unit/test_pipeline.py` uses stub modules injected through `sys.modules`, so the pipeline
tests run without datasets or trained weights. Tests that need the trained weights or the sample frames
(`samples/road_01.jpg`, `data/flir_samples/`) are skipped with a reason when those files are missing.

Layout: `tests/unit/` (one file per module), `tests/gui/` (GUI handlers, theme, KPI cards; they skip without gradio) and `tests/helpers/` (`fake_data.py` writes tiny TuSimple / BDD100K / FLIR trees in the real on-disk formats, `synthetic_road.py` renders a road clip with exact speed and time-to-collision, `camera_synthetic.yaml`, `fixtures/`).

## 14. Trained weights (included)

The three deployed models are committed in the repository, so `predict`, `demo` and `app.py` (all three tabs) work
right after cloning:

| File | Size | Model |
|---|---|---|
| `runs/lane_cnn_s0/best.pt` | 0.4 MB | lane patch CNN (E1, E1b, E7) |
| `runs/object_cnn_noaug_s0/best.pt` | 1.5 MB | object CNN, with `bias.json` (E5) and `temperature.json` (E6) |
| `runs/thermal_finetune_s1/best.pt` | 1.5 MB | thermal object CNN (E13) |

`tools/release/WEIGHTS_README.txt` describes them; `.gitignore` keeps every other `.pt` file out of git.
`config.yaml`, `meta.json` (seed, epochs, settings) and the learning curves (`curves.csv`, `curves.png`) of every run
are committed in `runs/<run>/`; the other run folders keep their curves, configs and metrics, but not their weight
files. Optimizer, learning rate, batch size, epochs and input sizes are in the `train:` block of the configs
(`configs/E2.yaml` lists both the lane CNN and the object models); the architectures are in `rsa/models.py`.

## 15. Training on Kaggle (E13 thermal)

The laptop has no usable GPU, so E13 trains on a free Kaggle GPU. The kit is in `tools/kaggle/` (full instructions and the local dry run in [tools/kaggle/README.md](../tools/kaggle/README.md)):

```bash
.venv/bin/python -m pytest tests/unit/test_thermal.py tests/unit/test_kaggle_kit.py -q   # local checks
.venv/bin/python tools/kaggle/driver.py all --dry-run      # prints every kaggle command, changes nothing
.venv/bin/python tools/kaggle/driver.py all                # bundle, upload (private), push, wait, download, unpack
```

`make_bundle.py` zips `rsa/`, `configs/`, `main.py`, `tests/`, `splits/`, `tools/kaggle/`, `requirements.txt` and the BDD object CNN (needed by the fine-tune arm) into `dist/kaggle/rsa-code-bundle/`. The kernel (`kernel/train_thermal.py`) runs a unit-test subset, `main.py prep --which flir`, one `main.py train configs/E13.yaml --arm A --seed S` per missing run and `main.py exp configs/E13.yaml`. `unpack` writes only `runs/E13/*`, `runs/thermal_*/*`, `splits/flir_*.txt` and `cache/thermal_counts.json`. Of the thermal weights, only the deployed run's (`runs/thermal_finetune_s1/best.pt`) is committed.
