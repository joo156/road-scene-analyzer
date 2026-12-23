"""The Gradio GUI (started by app.py): Image, Video and Thermal tabs on top of the same pipeline code as main.py.

- settings.py     project paths, the base config (configs/demo.yaml), GUI defaults
- model_cache.py  CNN seams, SIFT references, detector proposals, preload, per-run output folders
- image_tab.py    Image tab handlers (photo -> lanes, boxes, signs, distances, Grad-CAM)
- video_tab.py    Video tab handlers (clip -> annotated video, tracks, safety features, trip report)
- thermal_tab.py  Thermal tab handlers (FLIR thermal frame -> thermal CNN classes)
- layout.py       build_ui: the Blocks layout and the event wiring
- helpers.py      pure helpers (image loading, camera trapezoid, vanishing point), no gradio import
- theme.py, components.py, kpi.py, static/   look and feel (nothing there changes a result)

Importing this package sets GRADIO_ANALYTICS_ENABLED before any submodule can import gradio, so the GUI sends no
usage analytics (local only). helpers.py, components.py and kpi.py do not import gradio and are tested without it.
"""
import os

# Local only: no usage analytics sent to gradio servers (must be set before importing gradio).
os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')
