# Demo samples

The GUI examples and the `demo` inputs. All files here are part of the repository, so the Image and Video tabs have
their examples right after cloning (the Thermal tab examples are in `data/flir_samples/`).

Three real TuSimple TEST frames (official test set, 1280x720), copied from data/tusimple:

| sample | TuSimple image_id |
|---|---|
| road_01.jpg | clips/0530/1492626283076624822_0/20.jpg |
| road_02.jpg | clips/0530/1492626265087865031_0/20.jpg |
| road_03.jpg | clips/0530/1492626655850557510_0/20.jpg |

`boxes.csv` holds boxes drawn by eye on a 100 px grid (vehicles plus one background box in road_01
and road_03: a concrete barrier and roadside shrubs). They are demo inputs only, not evaluation labels.
`tools/demo/make_samples.py` can write synthetic placeholders instead; it overwrites road_0*.jpg and boxes.csv
(`git checkout samples/` restores the real files).

Video samples (`video_*.mp4`): `video_traffic`, `video_lane_change` and `video_highway` were written by
`tools/demo/make_sample_videos.py` from 10 TuSimple TEST clips each, chosen by rule (most vehicle boxes; first lane
crossings; every 100th easy clip). Each TuSimple clip is 1 s, so the video jumps every second.
`video_synthetic_collision` is rendered by `tests/helpers/synthetic_road.py` (a car closing in, so the collision
warning fires).
