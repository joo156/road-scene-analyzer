# Thermal object model (experiment E13)

A second object classifier for **thermal (long-wave infrared) frames**: it names each box as
**person, bicycle, car or background**. It is the same small CNN as the RGB model (E3), trained from
FLIR ADAS v2 thermal crops on a free Kaggle GPU, and it runs in its own **Thermal** tab of the GUI.

All numbers below come from `runs/E13/metrics.json` / `runs/E13/metrics.md` (produced by `configs/E13.yaml`).
Each test set was scored once, after training finished.

## 1. Summary

| | |
|---|---|
| Task | classify a given box in a thermal frame: background / person / bicycle / car |
| Model | `ObjectCNN` (`rsa/models.py`), 389,924 parameters, 64x64 input |
| Data | Teledyne FLIR ADAS v2, thermal frames 640x512, 8-bit white-hot |
| Training | 2 arms x 3 seeds, 30 epochs each, Kaggle Tesla T4, about 3.3 min per run |
| Best result | video test accuracy 0.945, macro-F1 0.796; image test accuracy 0.960, macro-F1 0.888 (fine-tuned arm, mean of 3 seeds) |
| Person / car F1 | 0.95 to 0.98 on both test sets |
| Deployed weights | `runs/thermal_finetune_s1/best.pt` (best **validation** macro-F1, 0.946); included in the repository |

Main findings:
1. People and cars are recognised reliably in thermal (F1 0.95 to 0.98).
2. A thermal-specific model is needed: our RGB model applied unchanged to thermal crops scores
   macro-F1 0.79 (background vs car, with its E5 bias); the thermal models score 0.95 to 0.97 on the same crops.
3. Starting from the RGB weights (fine-tune) is slightly better on average, but the gain is **not shown**
   statistically (video test +0.023 macro-F1, p = 0.10; image test +0.003, p = 0.61).
4. Bicycles are the weak class (F1 0.67 on the image test); the video test has too few bicycles to judge.

## 2. Thermal imaging explained (what the model needs, and why)

### 2.1 What a thermal camera sees
Everything warmer than absolute zero gives off invisible infrared radiation, and the warmer it is, the more it gives off.
A normal camera records **visible light reflected** off objects (so it needs sunlight or headlights). A thermal camera
records the **long-wave infrared (about 8 to 14 micrometres) that objects emit themselves**. That means:
- it works in **total darkness**, and is not blinded by oncoming headlights;
- **people and animals** (about 37 °C skin) stand out against a cooler night road;
- **cars** show warm engines, tyres, brakes and exhaust; **cyclists** show a warm body on a cooler frame;
- it sees **through smoke and light haze** better than a normal camera (dense fog and heavy rain still weaken it);
- it **cannot see through glass**: a windscreen blocks long-wave infrared, so a car thermal camera is mounted outside;
- it sees **no colour**: traffic-light colours and the print on signs are invisible to it.

How the sensor works: each pixel is a tiny **microbolometer** that warms up slightly when infrared hits it, which
changes its electrical resistance. The camera turns that into a number per pixel.

### 2.2 What "white-hot 8-bit gray" means
- **8-bit gray:** one brightness value per pixel, 0 to 255 (a single-channel image, no colour).
- **White-hot:** the warmest things are white, the coldest black. It is FLIR's default display mode and what all
  our training frames use. **Black-hot** is the same image inverted (warm = black).
- **Automatic gain (AGC):** the camera stretches each frame's own temperature range over 0 to 255. So brightness is
  **relative** (warmer than its surroundings), not an absolute temperature: the same person can be pure white at
  night and light gray on a hot afternoon.
- **Colour palettes** (iron, rainbow, inferno): the same temperature levels with colours painted on for people to
  read. They carry the same information as gray; the colours are not extra data.
- **Radiometric** cameras also store calibrated temperatures (usually 16-bit files, convertible to degrees C).
  FLIR ADAS includes such files; we trained on the 8-bit white-hot JPEGs.

### 2.3 What the model does, and what it does not do
- **Input:** one 8-bit white-hot thermal frame. **Output:** for each box, a class (background, person, bicycle, car)
  and a confidence (0 to 1).
- **How the boxes are found:** a pretrained COCO detector proposes where objects might be; our thermal CNN then looks
  at each 64x64 crop and decides what it is. The class shown is always our model's.
- **What it learned:** shapes plus heat patterns, for example the bright upright outline of a person, the warm
  wheels and engine area of a car, the warm body above a thin cool frame for a cyclist.
- **It does not measure temperature** and shows no degrees. It only uses relative brightness.
- **It does not estimate distance, lanes, signs or speed** for thermal frames (that needs a calibrated camera).

### 2.4 What input it accepts, and why
| accepted | why |
|---|---|
| frames from a real thermal (long-wave infrared) camera | the model learned heat patterns; only a thermal camera records them |
| white-hot 8-bit gray | identical to every training frame |
| around 640x512 pixels, road scene from a vehicle | the crops and minimum box size (16 px) are in frame pixels, as in training |
| black-hot, or a colour palette | only after converting back to white-hot gray (same information) |

| not accepted | why |
|---|---|
| normal colour photos, even converted to gray | they record reflected light, not heat: a black coat is dark in a photo but bright in thermal, a cold white car is the opposite, so the model's patterns do not apply |
| "thermal-look" filters or stock images | they are colour effects on normal photos, not heat |
| images with a temperature scale bar, logo or text overlay | crop those away first; the overlays confuse the detector |

### 2.5 How to get thermal images
**Cameras that produce them:**
- phone attachments: FLIR ONE (Teledyne FLIR), Seek Thermal Compact, InfiRay P2 Pro, TOPDON TC001;
- handheld thermal cameras (FLIR, Hikmicro, Seek), drone thermal cameras;
- cars with thermal "night vision" (offered on some premium models), and automotive cameras like the FLIR Boson used for FLIR ADAS.

To record road scenes: mount the camera **outside the glass** (or film through an open window), set the palette to
**white-hot**, turn off on-screen overlays, and export frames or video.

**Public datasets:**
- Teledyne FLIR ADAS (v1 and v2): the dataset this model was trained on;
- KAIST Multispectral Pedestrian: paired colour and thermal frames of street scenes;
- LLVIP: paired visible and infrared images for low-light pedestrian detection;
- CVC-14: day and night pedestrian sequences in far infrared.

**Web search terms:** `FLIR thermal dashcam night`, `thermal camera road pedestrians white hot`,
`LWIR street scene`, `FLIR ONE night street`, `thermal imaging traffic video`. Many web results use colour
palettes, have a temperature bar, or are fake "thermal-look" filters, so check the source.

### 2.6 Why it matters
**In real life:**
- Most pedestrian deaths happen in the dark: in US crash data (NHTSA) about three quarters of pedestrian fatalities
  occur in dark conditions, exactly when normal cameras see least.
- Thermal cameras are used in some cars' night-vision assistants and are studied for automatic emergency braking
  for pedestrians at night, alongside normal cameras and radar.
- The same idea helps search and rescue, firefighting (through smoke) and wildlife detection on roads.

**For this project:**
- It adds a **second sensor type**. The rest of the project works only with normal camera images; this part handles
  heat images too.
- It **measures the domain gap** instead of assuming it: our RGB model scores macro-F1 0.79 on thermal crops (with
  its bias), the thermal model 0.95. A different sensor needs its own training data.
- It shows **night robustness**: about 0.97 to 0.98 accuracy at night on both test sets.
- It tests **transfer learning** (starting from the RGB weights) with seeds and significance tests: an honest
  negative result (the benefit is not shown).
- It adds a **cloud training workflow** (Kaggle GPU) to a project developed on a laptop without a GPU.

### 2.7 Converting images: what is possible and what is not
- **Possible (exact): converting between thermal formats.** A black-hot frame, a colour-palette frame (iron, rainbow,
  inferno) or a 16-bit radiometric frame already contains the heat measurements, only stored or shown differently.
  These can be turned into white-hot 8-bit gray without losing or inventing anything: invert, read the palette
  colours back to levels, or scale 16-bit to 8-bit.
- **Not possible: turning a normal photo into a real thermal image.** A normal photo has no heat information.
  Making it gray, inverting it or applying a "thermal" colour filter only changes how it looks; the brightness
  still means "how much light was reflected", not "how warm it is". AI image translators can produce a thermal-looking
  image from a photo, but they guess the heat, so the result is not a measurement.
- So the only way to get valid input for this model is a **thermal camera** (or a thermal dataset).

### 2.8 If the camera already shows warm and cold, why do we need the model?
A thermal image shows **where it is warm**. It does not say **what** the warm thing is. A road scene at night has
many warm spots that are not road users: street lamps, car exhaust clouds, sun-heated walls, open shop doors,
manhole covers, animals, warm patches of asphalt. And people are not always the warmest thing (a heavy coat, a hot
day).

The model adds the **understanding**:
- it decides, for each warm region, whether it is a **person, a bicycle, a car or just background**;
- it gives a **confidence**, so a system can decide when to act;
- it works **automatically on every frame**, which a driver cannot do while watching the road. A car's computer cannot
  brake because "something is warm"; it can brake because "a person is in the lane".

In short: the thermal camera is the **eye** (it makes heat visible), the model is the **brain** (it recognises what
it sees). The colour you see in the app is not the model's work; it is only a display choice (section 2.9).

### 2.9 The display colour maps in the Thermal tab: Inferno, Turbo, Hot, Gray
The model **always** works on the original white-hot gray frame. The four buttons only change how that frame is
shown to you; they never change the prediction. Each one maps the same 0 to 255 levels to colours (OpenCV colour maps):

| colour map | coldest to warmest | good for |
|---|---|---|
| **Inferno** (default) | black, purple, red, orange, pale yellow | evenly spaced brightness steps, readable for colour-blind viewers and in print; a calm default |
| **Turbo** | dark blue, cyan, green, yellow, red | the strongest contrast: small temperature differences become different colours. It can suggest sharp borders that are not there |
| **Hot** | black, red, yellow, white | looks like glowing metal, close to the "iron" palette of many thermal cameras |
| **Gray** | black to white | the original white-hot frame, exactly what the model sees |

### 2.10 How the model helps in real life: examples
In each example a thermal camera on the car supplies the frame, the detector proposes boxes, and our model says
what each warm region is. A complete system would add tracking, distance and a warning or braking decision (the
Video tab already has tracking and a collision warning for normal cameras).

1. **A pedestrian on an unlit road at night.** A person in dark clothes walks along a country road. The headlights
   reach maybe 50 to 100 m and the person is hard to see. In thermal the body is bright against the cold road, and
   the model labels the region **person** with high confidence, so the car can warn the driver early. This is the
   situation where most pedestrian deaths happen (section 2.6), and where our model is strongest (about 0.97 to 0.98
   accuracy on night test frames).
2. **Glare from oncoming headlights.** On a two-lane road an oncoming car's high beams blind a normal camera and the
   driver for a moment. A thermal camera is not affected by visible light, so a person or cyclist beside the road
   stays visible and is still recognised.
3. **A cyclist without lights.** A cyclist at dusk with no lamp and no reflectors is almost invisible. In thermal the
   rider's body and warm tyres stand out; the model separates **bicycle** from **person** and **car**, which matters
   because a cyclist moves faster than a pedestrian and keeps to the lane edge. (Bicycle is our weakest class,
   F1 0.67, so this example shows the need for more bicycle training data.)
4. **Smoke or light haze.** Near a field fire or in light haze, a normal camera sees a grey wall. Long-wave infrared
   passes through smoke better, so warm cars and people ahead can still be detected. (Dense fog and heavy rain still
   weaken thermal images.)
5. **Telling a parked car from a running one.** A parked car that has been standing for hours looks cold, while a car
   that just stopped shows warm wheels and engine. The model labels both **car** from their shape; the warmth tells
   the driver which one might pull out.
6. **Counting people at a crosswalk without filming faces.** A roadside thermal camera at a pedestrian crossing can
   count people waiting at night and keep the "walk" signal or warning lights on longer. Thermal images show body
   shapes but no faces, which helps privacy.
7. **A second opinion next to the normal camera.** In a car with both cameras, the RGB model (Image tab) is better in
   daylight and can read signs and traffic-light colours; the thermal model is better in the dark and in glare. When
   both agree, the system can act with more confidence; when one camera is blinded, the other still works.

**Scope:** this is a course research prototype. It was tested on FLIR road footage only, it classifies boxes that a
separate detector proposes, and it is not safety-certified. A real driver-assistance product would need much more
data (more cameras, weather and countries), real-time speed on car hardware, and certified testing.

## 3. Dataset

**Source:** Teledyne FLIR ADAS dataset v2, via the Kaggle mirror `samdazel/teledyne-flir-adas-thermal-dataset-v2`
(11.9 GB, official layout `FLIR_ADAS_v2/`). Training and evaluation read the data on Kaggle; only the results were
downloaded.

**In the repository:**
- the 11 FLIR test frames shown as examples in the Thermal tab (`data/flir_samples/`);
- the deployed thermal weights (`runs/thermal_finetune_s1/best.pt`);
- the numbers, curves, configs and split lists of E13. The full dataset is not in git.

**Frames:** 8-bit thermal images, 640x512, "white-hot" (warmer = brighter), with COCO-style box annotations.
Each frame belongs to a video sequence (`extra_info.video_id`, also the `video-<id>` prefix of the file name).

**Classes used:** background, person, bicycle (FLIR `bike`), car. Not used: bus (0 boxes in the video test),
motorcycle (only 55 boxes in the official validation folder), and rare classes.

**Splits (grouped by video, so no drive appears in two splits):**

| split | source folder | frames | videos | role |
|---|---|---|---|---|
| train | `images_thermal_train` (90% of its videos) | 8,951 | 119 | training |
| val | `images_thermal_train` (10% of its videos) | 1,791 | 14 | choose the best epoch |
| test | `video_thermal_test` (official) | 3,749 | 8 | scored once |
| test_images | `images_thermal_val` (official) | 1,144 | 17 | scored once (second test set, more bicycles) |

Split lists: `splits/flir_{train,val,test,test_images}.txt`.

**Crops** (same recipe as the BDD100K RGB crops, `rsa/data/crops.py`): 64x64 letterbox crops with 10% padding, grey replicated
to 3 channels; boxes with a short side under **16 px** dropped (fixed before training: thermal people are tiny, median
short side about 9 px); person and car capped at 8,000 per split; one random background crop and one "hard" background
crop (centred on a traffic light or sign) per frame.

| split | background | person | bicycle | car |
|---|---|---|---|---|
| train | 8,772 | 8,000 | 3,574 | 8,000 |
| val | 1,976 | 2,800 | 1,077 | 8,000 |
| test (video) | 3,528 | 2,473 | 38 | 8,000 |
| test_images | 1,450 | 1,256 | 135 | 4,577 |

## 4. Model

`ObjectCNN` from `rsa/models.py`, unchanged from the RGB experiments:
four blocks of Conv 3x3, BatchNorm, ReLU and MaxPool (32, 64, 128, 256 channels), global average pooling,
Dropout 0.3 and one Linear layer to 4 classes. 389,924 parameters. Input normalisation (from the training crops):
mean 0.349, std 0.301 per channel.

## 5. Training

| setting | value |
|---|---|
| optimizer | AdamW, learning rate 0.001, weight decay 1e-4 |
| schedule | cosine annealing over 30 epochs (patience 30, so all 30 epochs run) |
| batch | 128 |
| loss | cross-entropy with inverse-frequency class weights |
| augmentation | off (E3 showed it did not help the RGB model) |
| model selection | the epoch with the best validation macro-F1 is saved as `best.pt` |
| seeds | 0, 1, 2 per arm |

**The one factor changed (arms):**
- **scratch:** random initial weights;
- **finetune:** start from our BDD RGB object CNN (`runs/object_cnn_noaug_s0/best.pt`): 24 of 26 tensors copied,
  the 4-class head replaced because the class list differs.

**Where and how it ran:** the project laptop is an Intel Mac without a GPU, so training ran on a free Kaggle GPU:
1. `tools/kaggle/make_bundle.py` zipped the project code (97 files, 2.2 MB) and uploaded it as a private Kaggle dataset.
2. `tools/kaggle/kernel/train_thermal.py` ran on Kaggle (Tesla T4, Python 3.13, torch 2.11, numpy 2.1) with the FLIR
   dataset attached: project tests (90 passed), `main.py prep --which flir`, the 6 training runs, `main.py exp configs/E13.yaml`.
3. `tools/kaggle/driver.py download` and `unpack` brought back the results zip (no images, no caches) into `runs/` and `splits/`;
   every checkpoint was checked to load with the laptop's torch 2.2.2.

Timeline on Kaggle (total 29 minutes): tests 1 min, crop preparation 7.4 min, 6 training runs of about 3.3 min each, evaluation 0.3 min.

| run | best validation macro-F1 | best epoch |
|---|---|---|
| thermal_scratch_s0 | 0.936 | 28 |
| thermal_scratch_s1 | 0.939 | 23 |
| thermal_scratch_s2 | 0.938 | 29 |
| thermal_finetune_s0 | 0.942 | 28 |
| thermal_finetune_s1 | **0.946** | 28 |
| thermal_finetune_s2 | 0.944 | 23 |

Learning curves: `runs/thermal_*_s*/curves.png`.

## 6. Results

### 6.1 Main table (mean +- std over 3 seeds)

| test set | arm | accuracy | macro-F1 | F1 background | F1 person | F1 bicycle | F1 car |
|---|---|---|---|---|---|---|---|
| video test (8 videos) | scratch | 0.942 +- 0.001 | 0.773 +- 0.006 | 0.925 | 0.965 | 0.249* | 0.954 |
| | finetune | 0.945 +- 0.007 | 0.796 +- 0.017 | 0.935 | 0.954 | 0.338* | 0.956 |
| image test (17 videos) | scratch | 0.958 +- 0.003 | 0.884 +- 0.008 | 0.953 | 0.948 | 0.663 | 0.973 |
| | finetune | 0.960 +- 0.000 | 0.888 +- 0.004 | 0.954 | 0.952 | 0.670 | 0.975 |

\* The video test has only 38 bicycle crops, all from one video, so that F1 is not reliable and pulls its macro-F1 down.
The image test (135 bicycle crops from 8 videos) is the fair bicycle number.

### 6.2 Scratch vs fine-tune

| test set | macro-F1 finetune minus scratch (per seed) | mean | paired t (3 seeds) | per-video sign test |
|---|---|---|---|---|
| video | +0.032, +0.007, +0.029 | +0.023 | p = 0.10 | finetune better on 3 of 8 videos, p = 0.73 |
| image | -0.000, +0.014, -0.004 | +0.003 | p = 0.61 | finetune better on 9, worse on 5, tied 3, p = 0.42 |

The benefit of starting from the RGB weights is not shown. With 3 seeds the test has low power, so
"not significant" means "not shown", not "no effect". The per-video test is the honest one: neighbouring
frames of a video are near duplicates, so per-crop tests (McNemar) are too optimistic.

### 6.3 Why a thermal model is needed (domain gap)

Scored only on crops whose true class the RGB model also knows (background, car):

| model | video test macro-F1 | image test macro-F1 |
|---|---|---|
| our RGB BDD model, unchanged | 0.667 | 0.617 |
| our RGB BDD model + E5 bias (as deployed in the Image tab) | 0.789 | 0.765 |
| thermal scratch | 0.943 | 0.967 |
| thermal finetune | 0.950 | 0.968 |

### 6.4 Day and night (FLIR metadata)

| test set | group | videos | accuracy scratch | accuracy finetune |
|---|---|---|---|---|
| video | night | 4 | 0.976 | 0.973 |
| video | day | 1 | 0.845 | 0.874 |
| image | night | 7 | 0.976 | 0.975 |
| image | day | 10 | 0.952 | 0.955 |

Night is easier: warm people and cars stand out against a cool background. In daytime the sun warms roads
and buildings, so the contrast drops. (The video test has only one labelled day video.)

### 6.5 Where it makes mistakes (fine-tune, summed over 3 seeds; rows = true class)

Video test:

| true \ predicted | background | person | bicycle | car |
|---|---|---|---|---|
| background | 10,338 | 25 | 50 | 171 |
| person | 89 | 7,038 | 77 | 215 |
| bicycle | 6 | 1 | 106 | 1 |
| car | 1,096 | 280 | 290 | 22,334 |

Image test:

| true \ predicted | background | person | bicycle | car |
|---|---|---|---|---|
| background | 4,155 | 40 | 28 | 127 |
| person | 29 | 3,658 | 47 | 34 |
| bicycle | 20 | 38 | 323 | 24 |
| car | 160 | 184 | 161 | 13,226 |

The main error is distant or partly hidden cars called background; bicycles are confused with people
(a rider is on them) and with cars.

## 7. In the app (Thermal tab)

- A separate tab with its own rules; the Image and Video tabs are not affected.
- Weights: chosen automatically as the run with the best **validation** macro-F1 (`thermal_finetune_s1`, 0.946);
  test scores are never used for that choice. `configs/demo.yaml` `thermal.weights` can force a file;
  `thermal.enabled: false` hides the tab.
- Boxes: the pretrained COCO detector only proposes regions (person, bicycle, car); our thermal CNN gives the class shown.
  Manual boxes can be typed into a table. Boxes under 16 px are skipped (the model never saw smaller crops).
- Display: inferno / turbo / hot / gray colour maps for viewing only; the model always sees the gray frame.
- A requirements card at the top states the rules: thermal frames only; people, bicycles and cars; no lanes, signs,
  distances or speed. The tab also checks each input and warns about colour images, non-8-bit data and other
  resolutions (the reasons are in section 2.4).
- Examples: 11 FLIR ADAS v2 test frames (`data/flir_samples/`, included in the repository).
- Its own Stop button cancels a running analysis; the previous result stays.
- Speed on the Intel Mac CPU: about 5 s per frame, almost all of it the detector.

## 8. Limitations

- Bicycles: few test examples in the video set; F1 0.67 on the image set.
- Only FLIR cameras: other thermal cameras (different lenses, resolutions, automatic gain) are not tested.
- Day video test: one labelled video only.
- The classifier names given boxes; how well the COCO detector proposes boxes on thermal frames was not measured.
- Distances, lanes, signs and speed are not available for thermal (no thermal camera calibration).

## 9. Reproduce

On Kaggle (as done here; needs a Kaggle account with phone verification and an API token in `~/.kaggle/`):
```
.venv/bin/python tools/kaggle/driver.py all      # bundle, upload (private), push, wait, download, unpack
```
On any machine with a GPU, without Kaggle: download the dataset to `data/flir/` (for example
`kaggle datasets download samdazel/teledyne-flir-adas-thermal-dataset-v2 -p data/flir --unzip`, so that it ends up in
`data/flir/FLIR_ADAS_v2/`; or change `paths.flir` in `configs/E13.yaml`). The fine-tune arm starts from the RGB object
CNN `runs/object_cnn_noaug_s0/best.pt`, which is included in the repository. Then:
```
python main.py prep --which flir                 # thermal crops + split lists
python main.py exp configs/E13.yaml              # 6 runs + evaluation -> runs/E13/metrics.{json,md}
```
The code picks the device automatically (NVIDIA GPU, Apple GPU, else CPU) and records it in each `meta.json`.
Results on other hardware are very close but not bit-identical; that is why 3 seeds are reported as mean +- std.
Existing `runs/thermal_*` folders are reused; move them away to retrain.

## 10. Files

| file | content |
|---|---|
| `configs/E13.yaml` | the experiment (data, classes, crops, training, arms, seeds) |
| `rsa/thermal.py` | thermal input, colour maps, classifier loading, weight choice, E13 scoring helpers |
| `rsa/data/flir.py` (`prep_flir`) | FLIR reader, grouped splits, crop preparation |
| `rsa/experiments/thermal_experiment.py` (`run_e13`, via `main.py exp`) | trains missing runs and evaluates |
| `tools/kaggle/` | bundle, Kaggle script, driver, README |
| `runs/E13/metrics.{json,md}` | all results, confusion matrices, predictions per test set |
| `runs/thermal_{scratch,finetune}_s{0,1,2}/` | curves, config, meta (only the deployed `thermal_finetune_s1/best.pt` is committed) |
| `splits/flir_*.txt` | the video-grouped split lists |
| `tests/unit/test_thermal.py`, `tests/gui/test_thermal_tab.py`, `tests/unit/test_kaggle_kit.py` | tests |
