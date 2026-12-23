# Configs

One complete YAML file per experiment (no inheritance, no includes). The single factor an experiment changes is listed
under `arms:`; every other key is identical between arms. Run any of them with

```bash
.venv/bin/python main.py exp configs/<name>.yaml
```

Each run writes `runs/<name>/metrics.json` and `runs/<name>/metrics.md`; every number in the report comes from one of
those files. Thresholds are tuned on validation only (`main.py tune`), and the lane experiments refuse to touch the
test split when the config differs from `runs/<name>/tuned.yaml`.

| Experiment | Question | Config | Results |
|---|---|---|---|
| E1 | Does the lane-patch CNN filter improve classical lane candidates (same RANSAC fit)? | `E1.yaml` | `runs/E1/` |
| E1b | Curved (quadratic) lanes and Kalman smoothing over the clip: final lane method | `E1b.yaml` | `runs/E1b/` |
| E1c | Lane-change tracker options (negative result, E1b stays final) | `E1c.yaml` | `runs/E1c/` |
| E2 | Dense MLP vs small object CNN on the same crops (3 seeds) | `E2.yaml` | `runs/E2/` |
| E3 | Object CNN without vs with affine augmentation (3 seeds) | `E3.yaml` | `runs/E3/` |
| E4 | Affine vs homography SIFT sign matching, mild vs strong perspective | `E4.yaml` | `runs/E4/` |
| E5 | Motorcycle and bus precision: val-tuned logit bias, focal loss, balanced sampler | `E5.yaml` | `runs/E5/` |
| E6 | Confidence calibration of the object CNN (temperature scaling) | `E6.yaml` | `runs/E6/` |
| E7 | Lane-departure warning from the lane offset, single frame vs temporal | `E7.yaml` | `runs/E7/` |
| E8 | Monocular distance from the ground-plane homography vs a size prior | `E8.yaml` | `runs/E8/` |
| E9 | Is Grad-CAM faithful (deletion / insertion, randomisation check)? | `E9.yaml` | `runs/E9/` |
| E10 | Optical flow (Lucas-Kanade with forward-backward check) on video | `E10.yaml` | `runs/E10/` |
| E11 | Lane method on our own phone videos (held-out test; waits for labelled footage) | `E11.yaml` | not run yet (no results folder) |
| E12 | Hough vs RANSAC line fitting (optional comparison) | `E12.yaml` | `runs/E12/` |
| E13 | Thermal classes (FLIR ADAS v2): from scratch vs fine-tuned from the BDD RGB CNN (3 seeds, Kaggle GPU) | `E13.yaml` | `runs/E13/` |

Other files:

| File | Used by |
|---|---|
| `demo.yaml` | `main.py demo`, `main.py predict` and the GUI (`app.py`): deployed weights, the `gui`, `fcw`, `egospeed`, `report` and `thermal` blocks (`thermal.enabled: false` hides the Thermal tab) |
| `camera_tusimple.yaml` | every config's `camera:` key: the 4 road points (image px) and the top-view rectangle of the TuSimple camera |
| `challenge_levels.yaml` | `tools/analysis/challenge_breakdown.py`: rules for the easy / moderate / difficult levels |
| `camera_custom.yaml` | written by the GUI's "Save camera YAML" button (not tracked until you add it) |

The preprocessing comparison and the tuning runs use `E1.yaml` (`main.py exp-preproc configs/E1.yaml`,
`main.py tune configs/E1.yaml`); E13 data come from `main.py prep --which flir`. Details: `docs/usage.md`.
