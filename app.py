"""Road Scene Analyzer GUI launcher: drop any road photo, clip or thermal frame and get the analysis with zero
clicks.

    .venv/bin/python app.py                 # http://127.0.0.1:7860, opens the browser
    .venv/bin/python app.py --no-browser    # headless (servers, screenshots); --port N for another port

Everything else lives in the rsa.gui package: layout.py builds the Blocks app (Image, Video and Thermal tabs),
image_tab.py, video_tab.py and thermal_tab.py hold the handlers, model_cache.py the cached models and the
background preload. All CV work is done by the rsa modules, the same code that main.py runs.
"""
from __future__ import annotations

import argparse
import logging

from rsa.gui import model_cache
from rsa.gui.layout import CSS, HEAD, JS, THEME, build_ui


def main():
    ap = argparse.ArgumentParser(description='Road Scene Analyzer GUI (local only)')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--no-browser', action='store_true', help='do not open a browser tab (headless runs)')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    model_cache.preload_models()   # background thread: CNN seams, SIFT references, detector + one warm-up inference
    build_ui().launch(server_name='127.0.0.1', server_port=args.port, share=False,
                      inbrowser=not args.no_browser, theme=THEME, css=CSS, js=JS, head=HEAD,
                      footer_links=[])   # no Gradio footer ("Use via API", "Built with Gradio", "Settings")


if __name__ == '__main__':
    main()
