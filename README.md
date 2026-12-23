# Road Scene Analyzer

A computer-vision pipeline for dash-cam road scenes, built for the CSE 353 Computer Vision final project. From one
photo it finds the ego-lane boundaries (classical candidates and RANSAC in a bird's-eye view, optionally cleaned by a
small lane-patch CNN), classifies vehicle boxes with our own CNN, matches reference traffic signs with SIFT and a
homography, and estimates distances with a calibrated ground plane. On video it adds tracking, a lane-departure
warning, a forward collision warning, the ego speed and a trip safety report; a third mode classifies people,
bicycles and cars in thermal camera frames. Every experiment is one YAML config and one command, and every reported
number traces back to a file in `runs/`.

**Live demo:** https://huggingface.co/spaces/YousefAlaa12/road-scene-analyzer (opens the current live version when
it is running; it is started on request).

| Image tab | Video tab | Thermal tab |
|---|---|---|
| ![Image tab: lanes, classified vehicles and summary cards on a road photo](docs/figures/screens/image_tab.png) | ![Video tab: the synthetic clip processed, with the collision warning and the ego speed](docs/figures/screens/video_tab.png) | ![Thermal tab: the input rules and the model card](docs/figures/screens/thermal_tab.png) |

The screenshots show a Wikimedia Commons photo ("Traffic signal at Calhoun and Gaines" by The Bushranger,
`annotations/sign_scenes/neg_03.jpg`) and our rendered synthetic clip.

## Features

**Image tab** (`rsa/gui/image_tab.py`): drop any road photo and the analysis runs at once.
- Ego-lane boundaries in green; the lane CNN can clean the classical candidates first ("CNN filter" switch, E1).
  When the TuSimple camera does not fit the photo, an automatic vanishing-point camera is tried once.
- Vehicle boxes from a pretrained COCO detector (used only to propose boxes), a sliding window over our CNN, or your
  own clicks; the class (car, bus, motorcycle or background) and its calibrated probability always come from our
  object CNN. Background boxes are listed in the table but not drawn.
- 5 reference signs matched with SIFT and a homography, outlined in magenta.
- Distances in metres and the optional "Gap to car ahead", only for the calibrated TuSimple camera (otherwise the
  table says "n/a (uncalibrated camera)").
- Grad-CAM for any classified box, the bird's-eye view, every pipeline stage, timings, and downloads (geometry JSON,
  predictions CSV).
- An examples gallery of 8 photos, all in the repository: 3 TuSimple test frames (`samples/road_*.jpg`) and
  5 Wikimedia Commons photos (`annotations/sign_scenes/`). A **Stop analysis** button appears while an analysis
  runs; it cancels the run and the previous result stays.

**Video tab** (`rsa/gui/video_tab.py`): drop a clip (mp4, mov) or pick a sample.
- Lanes smoothed over time, the lane-departure banner, tracked vehicles with id, class and probability.
- Forward collision warning from the growth of each tracked box (time-to-collision, any camera); ego speed in km/h
  from the road-plane motion (calibrated TuSimple camera only), with an over-the-limit note after a matched
  speed-limit-25 sign; per-frame sign search, distances and the optional gap to the car ahead.
- A self-contained HTML trip safety report (in the **Report** tab and the downloads) plus tracks and frames CSV.
- 4 sample clips in `samples/` (included in the repository): 3 from TuSimple test clips (made by
  `tools/demo/make_sample_videos.py`) and 1 synthetic collision clip. A **Stop processing** button ends the run
  after the current frame and keeps the frames already processed.
- The annotated MP4 is fast-start (`rsa/mp4_faststart.py`), so the browser starts playback at once. Known issue:
  playback works in Chrome; in Safari it is not solved yet.

**Thermal tab** (`rsa/gui/thermal_tab.py`): 8-bit thermal frames (white-hot gray, FLIR-like).
- People, bicycles and cars classified by our thermal CNN (E13, trained on FLIR ADAS v2 on a Kaggle GPU); the COCO
  detector only proposes boxes. The colour maps (inferno, turbo, hot, gray) are for display only.
- A requirements card (thermal frames only; people, bicycles and cars; no lanes, signs, distances or speed) and the
  installed model: the run with the best validation macro-F1 (`thermal_finetune_s1`, 0.946). Its trained weights are
  included in the repository (`runs/thermal_finetune_s1/best.pt`); without them the tab still displays the frame and
  says how to install them.
- 11 FLIR ADAS v2 example frames (`data/flir_samples/`, included in the repository) and its own Stop button.
  `thermal.enabled: false` in `configs/demo.yaml` hides the tab.

## Quick start

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-gui.txt
# Intel (x86_64) Mac: torch 2.2.2 is the last PyTorch with Intel macOS wheels, so add the constraints file:
#   .venv/bin/pip install -r requirements.txt -r requirements-gui.txt -c requirements-intel-mac.txt

.venv/bin/python app.py                        # GUI on http://127.0.0.1:7860 (--no-browser, --port N)
.venv/bin/python main.py demo --stub           # command line end to end, no weights needed
```

Run every command from the project root. The trained weights (`runs/`) and the GUI examples (`samples/`,
`data/flir_samples/`) are included in the repository, so the app runs right after the install with nothing else to
download. Without the weights the Image tab would still run with dummy models and say so. The datasets are only
needed for training and the experiments ([docs/usage.md](docs/usage.md), sections 2 and 3).

## Command line

`main.py` is the only command-line entry point (`.venv/bin/python main.py <command> --help` lists every option).

| Command | What it does |
|---|---|
| `prep [--which all\|tusimple\|bdd\|flir]` | read the datasets once, write the fixed split lists (`splits/`) and the training caches (`cache/*.npz`) |
| `train <config> [--model M] [--seed S] [--arm A]` | train the models of a config into `runs/<run>/` (an existing run with the same settings is reused) |
| `tune <config> [--steps 123\|45\|6]` | tune lane thresholds on the TuSimple validation split, write `runs/<E>/tuned.yaml` |
| `exp-preproc <config>` | compare gray / HSV candidates and Gaussian / bilateral filtering on validation |
| `exp <config>` | run one experiment end to end (E1 to E13), write `runs/<E>/metrics.json` and `metrics.md` |
| `predict --config C --images I [--boxes B] --out O` | images (and a boxes CSV) to overlays, top views, geometry JSON and predictions CSV |
| `evaluate --pred P [--gt G]` | score a predictions CSV against ground-truth boxes |
| `video <clip> --out O.mp4` | annotated video with lanes, lane departure and tracked vehicles, plus tracks and frames CSV |
| `video-stats` | reproduce the reported video numbers (proxy tracking statistics, runtime table) |
| `pick-points <image> --out cam.yaml` | click 4 road points once per camera and save a camera YAML |
| `demo [--stub]` | `predict` on the images in `samples/` with `configs/demo.yaml` |

Data preparation, training, output files and Kaggle are in [docs/usage.md](docs/usage.md).

## Project structure

```
road-scene-analyzer/
├── app.py                        GUI launcher: parses --port / --no-browser, preloads the models, starts Gradio
├── main.py                       command line: argparse sub-commands that call into rsa/
├── requirements.txt              core packages (numpy, scipy, scikit-learn, opencv, torch, torchvision, pandas, ...)
├── requirements-gui.txt          GUI extra (gradio, pinned)
├── requirements-intel-mac.txt    constraints for Intel Macs (torch 2.2.2, torchvision 0.17.2, numpy<2)
├── configs/                      one YAML per experiment; table in configs/README.md
│   ├── E1.yaml ... E13.yaml      experiment configs (E1, E1b, E1c, E2 to E13)
│   ├── demo.yaml                 deployed settings for demo, predict and the GUI (gui, fcw, egospeed, report, thermal)
│   ├── camera_tusimple.yaml      4 road points and the top-view rectangle of the TuSimple camera
│   └── challenge_levels.yaml     rules for the easy / moderate / difficult breakdown
├── rsa/                          the Python package
│   ├── pipeline.py               one image + boxes -> FrameResult -> overlay, top view, CSV rows, geometry JSON
│   ├── lanes.py                  lane candidates, bird's-eye homography, RANSAC / Hough fit, CNN patch filter, lane tracker
│   ├── models.py                 LaneCNN, ObjectCNN, dense baseline, device choice, the two CNN seams
│   ├── training.py               hand-written training loop, logit bias and temperature fitting
│   ├── confidence_calibration.py ECE, reliability bins, temperature scaling (E6)
│   ├── evaluate.py               lane metric, bootstrap CIs, classification metrics, metrics.md writer
│   ├── sign_matching.py          SIFT matching with affine or homography, synthetic warps (E4)
│   ├── box_proposals.py          COCO detector and sliding-window box proposals for the GUI
│   ├── distance.py               monocular distance (ground plane, size prior), gap to the car ahead (E8)
│   ├── gradcam.py                Grad-CAM for our CNNs and its faithfulness test (E9)
│   ├── tracking.py               SORT-style multi-object tracker
│   ├── video.py                  video mode: lanes, lane departure, proposals, tracking, safety features
│   ├── lane_departure.py         lateral offset and the lane-departure warning (E7)
│   ├── collision_warning.py      time-to-collision from box growth, forward collision warning
│   ├── ego_speed.py              ego speed from the road-plane motion
│   ├── trip_report.py            self-contained HTML trip safety report
│   ├── mp4_faststart.py          moves the MP4 index to the front so browsers play videos at once
│   ├── optical_flow.py           Lucas-Kanade tracks, ego motion, failure causes (E10)
│   ├── own_footage.py            held-out lane test on our own phone videos (E11)
│   ├── thermal.py                thermal input conversion, thermal classifier, Thermal tab pipeline (E13)
│   ├── data/                     dataset readers and the prep (main.py prep)
│   │   ├── tusimple.py           TuSimple labels, ego-lane ground truth, lane-patch prep
│   │   ├── bdd100k.py            BDD100K labels, object-crop prep
│   │   ├── flir.py               FLIR ADAS v2 thermal frames, video-grouped splits, thermal crop prep
│   │   ├── crops.py              32x32 lane patches and 64x64 letterboxed object crops
│   │   ├── splits.py             grouped train / val / test splits and the split files
│   │   ├── tags.py               difficulty tags (easy, shadow, night, faded, occluded)
│   │   └── common.py             .npz cache I/O and the process pool of the prep
│   ├── experiments/              the runners behind main.py exp, tune and exp-preproc
│   │   ├── common.py             run folder names, train-if-missing, CNN seams, SIFT references
│   │   ├── lane_experiments.py   validation tuning, preprocessing comparison, E1, E1b, E1c, E12
│   │   ├── classifier_experiments.py  E2, E3, E5, E6
│   │   ├── sign_experiments.py   E4
│   │   └── thermal_experiment.py E13
│   └── gui/                      the Gradio app
│       ├── layout.py             build_ui: the three tabs and the event wiring
│       ├── image_tab.py          Image tab handlers (camera choice, boxes, distances, Grad-CAM)
│       ├── video_tab.py          Video tab handlers (run_video, safety status cards, trip report preview)
│       ├── thermal_tab.py        Thermal tab handlers (thermal model choice, one frame)
│       ├── model_cache.py        cached CNNs, references and detector proposals, preload, per-run output folders
│       ├── settings.py           project paths, the base config (configs/demo.yaml), default camera sliders
│       ├── helpers.py            pure helpers: image loading, camera trapezoid, vanishing point (no gradio)
│       ├── theme.py              Gradio theme and the readers of static/
│       ├── components.py         HTML pieces: header, card heads, status badges, thermal cards
│       ├── kpi.py                summary cards, read from the status messages and tables
│       └── static/               style.css, head.css, thermal.css, app.js (optional motion layer)
├── tools/                        scripts, grouped by job (run as python tools/<group>/<script>.py)
│   ├── data/                     extract_tusimple.py, fetch_bdd.py (datasets), pseudo_label_boxes.py (TuSimple transfer boxes)
│   ├── labeling/                 label_lanes.py (E11 clicks), label_points.py (E10 clicks), own_data.py (own videos)
│   ├── analysis/                 significance.py, challenge_breakdown.py, measure_dash_period.py (E8)
│   ├── demo/                     make_samples.py, make_sample_videos.py, make_demo_refs.py, make_examples.py
│   ├── report/                   make_slides.py (the presentation deck)
│   ├── deploy/                   live demo: Kaggle launcher (kaggle_live/), landing page, public build
│   ├── release/                  WEIGHTS_README.txt (what the three committed weight files are)
│   └── kaggle/                   E13 on a Kaggle GPU: make_bundle.py, driver.py, kernel/, README.md
├── tests/
│   ├── unit/                     one test file per module (pipeline, lanes, data, models_and_training, ...)
│   ├── gui/                      GUI handlers, camera choice, distances and Grad-CAM, theme and summary cards, thermal tab
│   └── helpers/                  fake_data.py (tiny datasets in the real formats), synthetic_road.py, fixtures/
├── docs/                         usage.md (data, training, commands), results.md, thermal_model.md; figures/
├── annotations/                  our labels: TuSimple transfer boxes, sign references and scenes (SOURCES.csv), E10 / E11 clicks
├── splits/                       fixed split lists (committed)
├── runs/                         results per experiment and run: metrics, curves, tuned values, the 3 deployed weights
└── samples/                      GUI and demo examples: 3 TuSimple frames with boxes.csv, 4 sample clips
```

`data/` and `cache/` (datasets and training arrays) are not in git, except `data/flir_samples/` (the 11 Thermal tab
examples).

## Experiments

Numbers are copied from [docs/results.md](docs/results.md) and `runs/<E>/metrics.md`. Test splits are used once,
classifier results are mean +- std over 3 seeds, brackets are 95% bootstrap confidence intervals, and "not shown"
means the interval includes zero.

| | Question | Main result | Config | Results |
|---|---|---|---|---|
| E1 | Does the lane-patch CNN filter help classical lane candidates? | The filter removes 11.4% of false candidate pixels and 0.8% of true ones. With the final calibrated peak picker MAE 13.4 vs 14.1 px, difference -0.33 px [-0.83, +0.19], not shown; with a weak picker -9.2 px [-11.2, -7.3] | `configs/E1.yaml` | `runs/E1/` |
| E1b | Curved lanes and smoothing over the clip | CNN + temporal (the final lane method): valid 0.985, MAE 12.50 px vs 0.954 and 13.43 px; quadratic lanes are worse | `configs/E1b.yaml` | `runs/E1b/` |
| E1c | A lane-change tracker | Negative result: on lane-change frames MAE 227.0 vs 153.4 px for E1b, which stays final | `configs/E1c.yaml` | `runs/E1c/` |
| E2 | Dense MLP vs object CNN | Macro-F1 0.765 +- 0.003 (CNN) vs 0.506 +- 0.009 (dense); accuracy 0.880 vs 0.620 | `configs/E2.yaml` | `runs/E2/` |
| E3 | Affine augmentation for the object CNN | No gain: macro-F1 0.765 +- 0.003 with vs 0.779 +- 0.012 without | `configs/E3.yaml` | `runs/E3/` |
| E4 | Affine vs homography sign matching | Synthetic strong perspective: success 0.50 vs 0.06 (mild 0.98 vs 0.32); 23 real signs 0.52 vs 0.44, not shown (p = 0.63) | `configs/E4.yaml` | `runs/E4/` |
| E5 | Motorcycle and bus precision | A val-tuned logit bias lifts macro-F1 to 0.830 +- 0.005 (from 0.779) and motorcycle F1 to 0.683 (from 0.556); focal loss and a balanced sampler do not beat it | `configs/E5.yaml` | `runs/E5/` |
| E6 | Confidence calibration | Temperature T = 1.33 +- 0.11: ECE 0.013 (0.019 with the bias only, 0.026 baseline); labels unchanged | `configs/E6.yaml` | `runs/E6/` |
| E7 | Lane-departure warning | Warning F1 0.882 [0.862, 0.899] and offset MAE 0.057 m with temporal lanes, vs 0.864 and 0.070 m single frame | `configs/E7.yaml` | `runs/E7/` |
| E8 | Monocular distance | No ground-truth depth: size prior vs ground plane median relative difference +0.14 [0.09, 0.17]; the dash period on held-out drives suggests about 5% scale error | `configs/E8.yaml` | `runs/E8/` |
| E9 | Is Grad-CAM faithful? | Beats a centred baseline on deletion (-0.080 [-0.096, -0.065]) and insertion (+0.051 [+0.040, +0.062]); the object CNN passes the randomisation check | `configs/E9.yaml` | `runs/E9/` |
| E10 | Optical flow on video | On 80 clicked points over 19 frames Lucas-Kanade fails 0.194 vs 0.806 for the ego homography, median error 2.0 px | `configs/E10.yaml` | `runs/E10/` |
| E11 | Lanes on our own phone videos | Not run yet: waits for filmed and labelled footage | `configs/E11.yaml` | not run yet |
| E12 | Hough vs RANSAC line fitting | No difference in penalised MAE (21.14 vs 21.49 px, classical); Hough fits about twice as fast but refuses more frames; RANSAC stays | `configs/E12.yaml` | `runs/E12/` |
| E13 | Thermal classes: from scratch vs fine-tuned from the RGB CNN | Video test macro-F1 0.796 +- 0.017 (fine-tuned) vs 0.773 +- 0.006, not shown (p = 0.10); the RGB model unchanged reaches 0.667 on background vs car | `configs/E13.yaml` | `runs/E13/` |

[configs/README.md](configs/README.md) lists the same questions with their configs; the full tables, data counts and
limitations are in [docs/results.md](docs/results.md).

## Known limitations

- One calibrated camera: metres (distances, gaps, ego speed) only for the TuSimple camera; other cameras show
  "n/a (uncalibrated camera)", and their lanes are marked as fitted with an uncalibrated camera.
- Lane changes: the lane prior and the Kalman gate keep the old lane (E1b); the E1c tracker did not fix it.
- Video playback: the annotated MP4s play in Chrome; playback in Safari is not solved yet.
- Collision warning and ego speed are checked on synthetic clips only (our data has no time-to-collision or speed
  labels).

## Data and trained weights

The datasets are not in git: TuSimple lane detection, BDD100K and, for E13, Teledyne FLIR ADAS v2 (read on Kaggle).
Only the GUI examples taken from them are included (`samples/`, `data/flir_samples/`). Where to put each dataset and
how to prepare it: [docs/usage.md](docs/usage.md), sections 2 and 3.

The trained weights the app uses are included in the repository, so nothing has to be downloaded:

| File | Size | Model |
|---|---|---|
| `runs/lane_cnn_s0/best.pt` | 0.4 MB | lane patch CNN, the CNN filter (E1, E1b, E7) |
| `runs/object_cnn_noaug_s0/best.pt` | 1.5 MB | object CNN for the vehicle classes, with `bias.json` (E5) and `temperature.json` (E6) |
| `runs/thermal_finetune_s1/best.pt` | 1.5 MB | thermal object CNN for the Thermal tab (E13) |

The other run folders in `runs/` keep their curves, configs and metrics, but not their weight files.

E13 trains on a free Kaggle GPU with one command (`.venv/bin/python tools/kaggle/driver.py all`; steps in
[tools/kaggle/README.md](tools/kaggle/README.md) and [docs/usage.md](docs/usage.md)).

## Testing and reproducibility

```bash
.venv/bin/python -m pytest tests -q            # 451 tests, no datasets or weights needed (a few minutes)
.venv/bin/python -m pytest tests/unit -q       # without the GUI tests
```

- `tests/unit/` has one file per module, `tests/gui/` the GUI handlers (gradio is imported, nothing is launched),
  `tests/helpers/` the fake datasets and the synthetic road clip with exact speed and time-to-collision. Tests that need
  the trained weights or the sample frames skip with a reason when those files are missing.
- One complete config per experiment; the single changed factor is listed under `arms:`.
- The test split is used once: thresholds are tuned on validation only, and the lane experiments refuse to run on
  test when the config differs from `runs/<E>/tuned.yaml`.
- Splits are fixed and committed in `splits/`, grouped by clip, drive or video, so no source appears in two splits.
- Seeds are set for `random`, `numpy` and `torch` and recorded in each run's `meta.json`; a run folder trained with
  different settings is never silently reused.
- Failure is a value: functions return a status (`ok`, `insufficient_evidence`, `failed`, ...) instead of raising on
  a bad image.

## Documentation

- [docs/usage.md](docs/usage.md): setup, datasets, data preparation, training, experiments and every command.
- [docs/results.md](docs/results.md): all experiment results (E1 to E13), data counts and limitations.
- [docs/thermal_model.md](docs/thermal_model.md): the thermal model (E13): data, training, results and how thermal
  imaging works.

## Credits

No code was copied from other projects; everything in `rsa/`, `main.py`, `app.py` and `tools/` was written for this
project.

- **Libraries**: OpenCV (color conversion, morphology, Sobel, homography, SIFT, Lucas-Kanade, Hough), NumPy, SciPy
  (`find_peaks`, Hungarian matching, bootstrap), scikit-learn (`RANSACRegressor`, `GroupShuffleSplit`, metrics),
  PyTorch and torchvision (layers, training), pandas, PyYAML, Matplotlib, Gradio (GUI).
- **Pretrained model**: torchvision `fasterrcnn_resnet50_fpn_v2` (COCO), used only to propose boxes in the GUI and to
  pseudo-label the 60 TuSimple transfer images; every class we report comes from our own CNNs.
- **Methods implemented from their papers**: RANSAC (Fischler and Bolles 1981), SIFT ratio test (Lowe 2004), SORT
  tracking (Bewley et al. 2016), Grad-CAM (Selvaraju et al. 2017), temperature scaling (Guo et al. 2017),
  insertion / deletion metrics (Petsiuk et al. 2018), randomisation sanity check (Adebayo et al. 2018).
- **Data**: TuSimple lane detection; BDD100K (Yu et al. 2020); Teledyne FLIR ADAS v2 thermal dataset (read on Kaggle
  from the mirror `samdazel/teledyne-flir-adas-thermal-dataset-v2`). The example frames in `samples/` come from
  TuSimple and those in `data/flir_samples/` from FLIR ADAS v2.
- **Images**: reference signs and road scenes from Wikimedia Commons, with the author of each image in
  `annotations/ref_signs/SOURCES.csv` and `annotations/sign_scenes/SOURCES.csv`. The synthetic collision clip is
  rendered by `tests/helpers/synthetic_road.py` with a vehicle sprite taken from `annotations/sign_scenes/neg_04.jpg`.

## Team

Mohamed Sameh, Hana Medhat, Yomna, Jana Shaheen and Yousef Alaa.
