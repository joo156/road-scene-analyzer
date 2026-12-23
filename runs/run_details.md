# Run details: resolution, hardware, processing time, training time

Collected by `tools/challenge_breakdown.py` from existing run files (sources named per row); only the Grad-CAM per-crop latency was measured by the tool itself. Nothing was retrained.

## Image resolution

| data / stage | native | processed |
|---|---|---|
| TuSimple frames (lanes, E1/E1b/E7, video) | 1280x720 (56 sampled) | full 1280x720, no resize (pipeline frame); eval rows y=430..710 |
| Top view (inverse perspective) | road trapezoid of the 1280x720 frame | 640x720 (configs/camera_tusimple.yaml) |
| Lane patches (lane CNN, pipeline filter) | top view | 32x32 px, stride 16 at inference; training cache stride 32 |
| BDD100K images (object crops) | 1280x720 (2533 test images) | 64x64 letterbox crops, 10% context pad, box short side >= 24 px |
| Sign scenes (E4 real) | 1280x854 (1), 1280x960 (11), 1280x1925 (1), 1280x1707 (4), 1280x1020 (1), 1024x768 (1), 1280x824 (1), 1280x720 (1), 1280x1709 (1), 1280x808 (1), 576x432 (1), 1280x853 (1) | native size; references downscaled to max side 600 px |
| E4 synthetic | TuSimple 1280x720 backgrounds | native |
| GUI uploads | any | 1280x720 (resize + centre crop or pad to 16:9, rsa/gui_helpers.py); preview 960x540 |


## Hardware and software

| item | value |
|---|---|
| Machine | MacBook Air, Apple M3, 8 (4 Performance and 4 Efficiency), 24 GB |
| GPU | Apple M3 integrated GPU (10 cores), used through PyTorch MPS; no CUDA |
| OS | macOS 27.0 (macOS-27.0-arm64-arm-64bit) |
| Python | 3.11.18 |
| PyTorch | 2.15.0 (MPS available: True) |
| OpenCV | 4.14.0 |
| NumPy / scikit-learn / SciPy / pandas | 2.4.6 / 1.9.1 / 1.17.1 / 3.1.1 |
| Device per stage | training and CNN inference in E1/E1b/E7/video: MPS; lane geometry, RANSAC, SIFT: CPU; challenge breakdown inference: CPU |

Hardware lines recorded in the runs (all identical): `macOS-27.0-arm64-arm-64bit | arm | python 3.11.18 | torch 2.15.0 device mps`

## Processing time (Apple M3; CNNs on MPS unless noted)

| source | what | n | median_ms | mean_ms | note |
|---|---|---|---|---|---|
| runs/E1/metrics.md | lane path, classical, per 1280x720 image | 2782 | 34.5 | 38.6 | no CNN |
| runs/E1/metrics.md | lane path, cnn, per 1280x720 image | 2782 | 67.7 | 84.6 | patch filter median 32.6 ms |
| runs/E1/metrics.md | lane path, cnn_soft, per 1280x720 image | 2782 | 68.6 | 79.0 | patch filter median 31.0 ms |
| runs/E1b/metrics.md | lane path, classical, per processed frame | 2782 | 17.0 | 19.8 | no CNN |
| runs/E1b/metrics.md | lane path, cnn, per processed frame | 2782 | 36.8 | 41.3 | patch filter median 20.3 ms |
| runs/E1b/metrics.md | lane path, cnn_quad, per processed frame | 2782 | 45.4 | 54.3 | patch filter median 20.3 ms |
| runs/E1b/metrics.md | lane path, cnn_temporal, per processed frame | 55640 | 36.6 | 41.7 | patch filter median 20.0 ms |
| runs/E1b/metrics.md | lane path, cnn_quad_temporal, per processed frame | 55640 | 45.1 | 54.6 | patch filter median 20.0 ms |
| runs/E1b/metrics.md | lane path, classical_temporal, per processed frame | 55640 | 16.6 | 19.5 | no CNN |
| runs/E1b/metrics.md | cnn_temporal, per 20-frame clip | 2782 | 736.2 | 833.0 | 41.7 ms per frame |
| runs/E1b/metrics.md | cnn_quad_temporal, per 20-frame clip | 2782 | 906.3 | 1092.2 | 54.6 ms per frame |
| runs/E1b/metrics.md | classical_temporal, per 20-frame clip | 2782 | 333.9 | 390.3 | 19.5 ms per frame |
| runs/E7/metrics.md | E7 lane evidence + both fits + offsets, per frame (test) | 55640 | 31.2 | 37.9 | lanes + offsets, MPS |
| runs/video/runtime.md | video mode, proposals every 1 frame(s), per frame | 100 | 455.8 | 460.6 | 2.2 fps; lanes 39, COCO proposer 409 per call, classify 7.6, tracking 0.16, draw/write 5.3 ms |
| runs/video/runtime.md | video mode, proposals every 5 frame(s), per frame | 100 | 33.3 | 114.5 | 8.7 fps; lanes 27, COCO proposer 407 per call, classify 2.8, tracking 0.06, draw/write 5.1 ms |
| runs/video/runtime.md | video mode, proposals every 10 frame(s), per frame | 100 | 32.1 | 73.2 | 13.7 fps; lanes 27, COCO proposer 409 per call, classify 2.8, tracking 0.04, draw/write 4.8 ms |
| runs/E4/trials.csv | sign matching (SIFT + RANSAC), affine, mild warp, per trial | 50 | 139.0 | 140.0 | 5 references, CPU |
| runs/E4/trials.csv | sign matching (SIFT + RANSAC), homography, mild warp, per trial | 50 | 133.1 | 133.6 | 5 references, CPU |
| runs/E4/trials.csv | sign matching (SIFT + RANSAC), affine, strong warp, per trial | 50 | 147.7 | 149.3 | 5 references, CPU |
| runs/E4/trials.csv | sign matching (SIFT + RANSAC), homography, strong warp, per trial | 50 | 141.1 | 147.0 | 5 references, CPU |
| runs/demo/summary.csv | single-image pipeline (same rsa.pipeline.run as the GUI): lanes (CNN filter) | 3 | 61.7 | 93.6 |  |
| runs/demo/summary.csv | single-image pipeline (same rsa.pipeline.run as the GUI): objects (classify given boxes) | 3 | 23.3 | 18.5 |  |
| runs/demo/summary.csv | single-image pipeline (same rsa.pipeline.run as the GUI): signs (5 references) | 3 | 38.7 | 43.7 |  |
| runs/demo/summary.csv | single-image pipeline (same rsa.pipeline.run as the GUI): whole pipeline | 3 | 104.5 | 155.8 | samples/road_01..03; road_01 patch filter 147 ms vs 27-46 ms on the others, likely warm-up |
| measured by tools/challenge_breakdown.py | Grad-CAM, one 64x64 crop (cpu) | 50 | 2.8 | 2.9 | deployed seed-0 object CNN, after warm-up |
| measured by tools/challenge_breakdown.py | Grad-CAM, one 64x64 crop (mps) | 50 | 11.4 | 13.2 | deployed seed-0 object CNN, after warm-up |
| runs/E9/metrics.md | E9 whole faithfulness evaluation (500 crops x maps x curves, lane maps, 3 seeds) | 1 | 1812300.0 | 1812300.0 | 1812 s wall |
| runs/E1b/metrics.json | E1b whole test run (all arms, 2,782 clips) | 1 | 4858432.9 | 4858432.9 | 81 min wall |

Notes: E1 and E1b ran the same single-frame lane code; E1 timings are about twice the E1b ones, although E1b reproduces E1 image for image, so the work is identical. The logs do not record why (machine load during the E1 run is the likely cause, not verified). Both are reported; the E1b numbers are the later and lower measurement, the E1 numbers an upper bound. The GUI Timings tab shows `rsa.pipeline.run` stage timings live per upload plus GUI extras (camera check, proposals, distances, stage images); it does not save them, so the demo run of the same pipeline is used here. The COCO proposer (about 408 ms per call on MPS) dominates every mode that uses automatic boxes.

## Training time (runs/*/meta.json; MPS, batch 128, 30 epochs, cosine LR)

| run | model | params | epochs | best_epoch | train_min | s_per_epoch |
|---|---|---|---|---|---|---|
| dense_aug_s0 | dense | 6358148 | 30 | 22 | 2.1 | 4.3 |
| dense_aug_s1 | dense | 6358148 | 30 | 26 | 2.5 | 4.9 |
| dense_aug_s2 | dense | 6358148 | 30 | 24 | 2.4 | 4.8 |
| lane_cnn_s0 | lane_cnn | 93601 | 30 | 30 | 23.5 | 46.9 |
| object_cnn_aug_s0 | object_cnn | 389924 | 30 | 21 | 11.6 | 23.1 |
| object_cnn_aug_s1 | object_cnn | 389924 | 30 | 26 | 14.1 | 28.2 |
| object_cnn_aug_s2 | object_cnn | 389924 | 30 | 27 | 16.0 | 32.1 |
| object_cnn_noaug_focal2_wsqrt_s0 | object_cnn | 389924 | 30 | 18 | 8.5 | 17.1 |
| object_cnn_noaug_focal2_wsqrt_s1 | object_cnn | 389924 | 30 | 24 | 8.9 | 17.8 |
| object_cnn_noaug_focal2_wsqrt_s2 | object_cnn | 389924 | 30 | 27 | 9.7 | 19.4 |
| object_cnn_noaug_s0 | object_cnn | 389924 | 30 | 18 | 11.0 | 22.0 |
| object_cnn_noaug_s1 | object_cnn | 389924 | 30 | 24 | 11.3 | 22.7 |
| object_cnn_noaug_s2 | object_cnn | 389924 | 30 | 25 | 8.4 | 16.9 |
| object_cnn_noaug_wnone_balanced_s0 | object_cnn | 389924 | 30 | 14 | 9.1 | 18.2 |
| object_cnn_noaug_wnone_balanced_s1 | object_cnn | 389924 | 30 | 21 | 8.4 | 16.8 |
| object_cnn_noaug_wnone_balanced_s2 | object_cnn | 389924 | 30 | 21 | 8.3 | 16.7 |

E5 / E6 post-hoc steps (logit bias, temperature) are fitted on val in seconds and are not separate trainings.
