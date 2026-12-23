# Free live demo (Kaggle + a permanent landing page)

The app runs on a free Kaggle CPU machine and gets a public Gradio link (`https://xxxx.gradio.live`). That link
changes every time the demo is started, so share the **permanent page** instead. It always sends visitors to the
link that is live right now:

**https://huggingface.co/spaces/YousefAlaa12/road-scene-analyzer**

This needs no credit card, no student check and no daily commits.

## Start the demo (one command)

From the project folder:

```bash
.venv/bin/python tools/deploy/kaggle_live/live.py all
```

The command packs the app, uploads it to Kaggle as a private dataset, starts the Kaggle run and waits. When the
demo is up (about 3 to 6 minutes) it prints:

```
  LIVE LINK: https://xxxx.gradio.live
  permanent page (always forwards to the current link): https://huggingface.co/spaces/YousefAlaa12/road-scene-analyzer
```

From that moment the permanent page shows a big **Open the live demo** button, and on its direct address it
opens the demo by itself.

## How long it lives

- One run lasts up to **12 hours** (Kaggle's limit for a CPU session). The demo stops by itself after 11 h 45 min.
- When the run ends, the `gradio.live` link stops working. The permanent page then says "The live demo is not
  running right now".
- To keep it online, start it again (the same command). The new run gets a new link, and the permanent page
  follows it by itself. Nothing in the repository changes. While a run is still going, the command uploads and
  starts nothing; it only prints the current link.

## See the current link

```bash
.venv/bin/python tools/deploy/kaggle_live/live.py link
```

Or open the permanent page. Or open the Kaggle notebook https://www.kaggle.com/code/yousefalaaaa/rsa-live-demo,
click the running version and look in its **Log** for the framed line `LIVE LINK: https://...`.

## Stop it early

Open https://www.kaggle.com/code/yousefalaaaa/rsa-live-demo, open the running version (or **View Active Events**
at the bottom left of kaggle.com) and click **Stop** / **Cancel run**. The link dies right away. The permanent
page notices within about 45 minutes.

## Other commands

| Command | What it does |
|---|---|
| `live.py upload` | rebuild `dist/hf-space` from the project and upload it again (run this after changing the app) |
| `live.py start` | start a new run with the uploaded app (refuses while a run is already going; `--force` overrides) |
| `live.py status` | is the Kaggle run queued, running, complete or failed? |
| `live.py link` | the current link, how old it is, and the permanent page (`--wait 600` keeps looking for 10 min) |
| `live.py landing` | publish the permanent page again (only needed if it was deleted or changed) |
| `--dry-run` | with any command: print what would run, change nothing |

## How it works (for the curious)

- `live_kernel.py` is the Kaggle script. It unpacks the app, installs `gradio==6.32.0` (keeping Kaggle's own
  torch), starts the same locked public app as the Hugging Face version (`tools/deploy/space_app.py`) with
  `share=True`, prints the link and writes it to `/kaggle/working/LIVE_LINK.txt`. It checks the link every
  minute and opens a new one if it stops answering.
- It also posts the link to a free message relay (ntfy.sh) under the random topic name in `live_config.json`,
  again every 20 minutes and "offline" at the end. The permanent page (`landing/index.html`, a free static
  Space) reads the newest message. It only accepts an address of the form `https://<name>.gradio.live`.
- The Kaggle notebook and the uploaded dataset stay private. Only the `gradio.live` link and the permanent
  page are public.
- In the public demo a video run covers at most 150 frames, and one job runs at a time (others wait in a queue).
