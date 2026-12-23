# E13 on Kaggle (thermal object classification, FLIR ADAS v2)

The laptop has no usable GPU, so E13 trains on a free Kaggle GPU. One command uploads the code as a
PRIVATE Kaggle dataset, pushes a private script kernel that reads the FLIR mirror on Kaggle, waits for it,
downloads the results and unpacks them into this project. Nothing of the FLIR data comes back to the laptop
except numbers, curves and the trained weights (of those, only the deployed `runs/thermal_finetune_s1/best.pt` is
committed).

| File | What it is |
|---|---|
| `make_bundle.py` | builds `dist/kaggle/rsa-code-bundle/rsa_bundle.zip` (rsa/, configs/, main.py, tests/, splits/, tools/kaggle/, requirements.txt, and the BDD model `runs/object_cnn_noaug_s0/{best.pt,bias.json,temperature.json,...}` for the fine-tune arm) plus `dataset-metadata.json` |
| `kernel/train_thermal.py` | the Kaggle script kernel: unpack bundle, print versions + CUDA check, unit-test subset, `main.py prep --which flir`, one `main.py train configs/E13.yaml --arm A --seed S` per run, `main.py exp configs/E13.yaml`, checkpoint check, results zip |
| `kernel/kernel-metadata.json` | template (`USERNAME` is filled in by the driver): private, GPU T4, internet off, inputs = the code bundle + `samdazel/teledyne-flir-adas-thermal-dataset-v2` |
| `driver.py` | runs the `kaggle` CLI: bundle, upload, push, wait, download, unpack (each step also on its own) |

## The user (once)

1. Kaggle account with a **verified phone number** (kaggle.com > Settings > Phone verification); without it
   Kaggle gives no GPU.
2. API token for the CLI: done (`~/.kaggle/access_token`). Never paste it into code, chats or commits.
3. Data: the kernel reads the Teledyne FLIR ADAS v2 dataset from the Kaggle mirror
   `samdazel/teledyne-flir-adas-thermal-dataset-v2`. Nothing to click: the mirror needs no "join" step, and the
   kernel attaches it by name.

## The lead (commands, from the project root)

```bash
.venv/bin/python -m pytest tests/unit/test_thermal.py tests/unit/test_kaggle_kit.py -q      # local checks
.venv/bin/python tools/kaggle/driver.py all --dry-run                              # shows every kaggle command
.venv/bin/python tools/kaggle/driver.py all --kaggle /Users/mac/.venvs/kaggle-cli/bin/kaggle
```

`all` = `bundle` -> `upload` (creates the private dataset `<user>/rsa-code-bundle`, or a new version of it, and
waits until Kaggle says ready) -> `push` (kernel `<user>/rsa-thermal-e13` on `NvidiaTeslaT4`) -> `wait` (polls
every minute) -> `download` (`dist/kaggle/output/rsa_thermal_results.zip` + logs) -> `unpack`. The username
comes from `kaggle config view` (or `--user NAME`). Steps can be run one by one with the same flags, e.g.
`driver.py status`, `driver.py wait`, `driver.py download`, `driver.py unpack`.

`unpack` writes only `runs/E13/*`, `runs/thermal_*/*`, `splits/flir_*.txt` and `cache/thermal_counts.json`;
it refuses anything else (no code or config is overwritten) and refuses a `--quick` results zip.
Commit afterwards: `runs/E13/` (metrics.json, metrics.md, predictions_*.csv, confusion_*.png, config_used.yaml),
`runs/thermal_*/` (curves, config.yaml, meta.json) and `splits/flir_*.txt`. `.gitignore` keeps the `best.pt` files
out of git, except the deployed `runs/thermal_finetune_s1/best.pt`.

## Time

Kaggle T4, estimate: unpack + tests 2 to 3 min, prep 3 to 8 min (reads about 15,600 thermal JPEGs and the
coco/index json files), 6 training runs of 30 epochs on about 30k to 40k crops each (the BDD run with 31k crops
took 22 s per epoch on an M3 GPU; a T4 should be similar or faster: 5 to 12 min per run), evaluation 1 to 2 min.
Total about 45 to 90 min, far below Kaggle's 12 h session limit and about a twentieth of the weekly 30 h GPU quota.
The kernel stops starting new runs after `--max-hours` (default 9) and writes the results zip after every
finished run, so a crash or timeout keeps the finished runs.

## Resume / rerun

Finished runs are never retrained: `train_if_missing` reuses a run folder with identical settings. To resume
after a stop, give the kernel the earlier `rsa_thermal_results.zip` as an input (upload it as another private
dataset and add it to `dataset_sources`, or add the earlier kernel version under `kernel_sources`): the kernel
finds the zip under `/kaggle/input`, restores `runs/thermal_*` and trains only what is missing. A plain rerun of
everything is about an hour anyway.

## Local dry run of the kernel (no GPU, synthetic data)

```bash
.venv/bin/python -c "import sys; sys.path.insert(0, '.'); from tests.helpers.fake_data import make_fake_flir; \
  make_fake_flir('/tmp/flirfake/FLIR_ADAS_v2', frames_per_video=6, videos={'train': 4, 'val': 2, 'test': 2})"
.venv/bin/python tools/kaggle/make_bundle.py --out /tmp/flirfake/bundle
.venv/bin/python tools/kaggle/kernel/train_thermal.py --bundle /tmp/flirfake/bundle/rsa_bundle.zip \
  --flir /tmp/flirfake/FLIR_ADAS_v2 --work /tmp/flirfake/work --quick --keep-work
```

`--quick` = 2 epochs and seeds [0, 1] in the working copy of the config: a plumbing check, never a result.

## Troubleshooting

* "code bundle not found" / "FLIR ADAS v2 not found": the kernel searches `/kaggle/input/**` for
  `rsa_bundle.zip` (or an extracted `rsa_bundle/main.py`) and for a folder holding `images_thermal_train/` and
  `video_thermal_test/`. Check the two `dataset_sources` in `dist/kaggle/kernel/kernel-metadata.json`.
* "CUDA smoke test failed": the session's torch cannot drive that GPU; the kernel then trains on CPU (slower,
  still within the limit). P100 is retired on Kaggle; the metadata asks for T4.
* Each step's full output is in the kernel log and in `runs/E13/kaggle_logs/` inside the results zip.

## Data handling

The FLIR data are only read on Kaggle; the crop caches are deleted at the end of the kernel, and the code dataset
and the kernel are private. Of the six thermal runs, only the deployed `runs/thermal_finetune_s1/best.pt` is
committed.
