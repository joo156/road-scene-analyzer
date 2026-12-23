"""Look and feel of the Gradio GUI: the theme, and the stylesheet, head tags and motion script read from
rsa/gui/static/ (style.css, thermal.css, head.css, app.js).

Dark-first glass on a near-black blue-slate page, one cyan-to-violet accent. Light and dark values are identical
on purpose, so the app looks the same whatever the operating system prefers. Fonts are plain local font names (no
GoogleFont), so the page makes no font request. Kept apart from the analysis code: nothing here changes a result.
gradio is imported lazily (make_theme only), so rsa.gui.kpi and rsa.gui.components stay plain Python and are tested
without a browser.
"""
from __future__ import annotations

import os

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')

FONT = ['-apple-system', 'BlinkMacSystemFont', 'SF Pro Display', 'SF Pro Text', 'Inter', 'system-ui', 'Segoe UI',
        'Roboto', 'Helvetica Neue', 'Arial', 'sans-serif']
FONT_MONO = ['SF Mono', 'ui-monospace', 'Menlo', 'Monaco', 'Consolas', 'monospace']

ACCENT = '#22d3ee'          # electric cyan
ACCENT_2 = '#818cf8'        # indigo
ACCENT_3 = '#c084fc'        # violet
GRADIENT = f'linear-gradient(115deg, {ACCENT} 0%, {ACCENT_2} 55%, {ACCENT_3} 100%)'
TEXT = '#e7ecf5'
TEXT_MUTED = '#a7b2c4'
TEXT_HELP = '#8d9ab0'
LINE = 'rgba(148, 163, 184, 0.16)'
LINE_STRONG = 'rgba(148, 163, 184, 0.28)'
# Dark check mark: the checked box is filled with the bright accent, so a white tick would be too faint.
CHECK = ("url(\"data:image/svg+xml,%3csvg viewBox='0 0 16 16' fill='none' xmlns='http://www.w3.org/2000/svg'%3e"
         "%3cpath d='M4 8.4l2.6 2.6L12 5.6' stroke='%2306101c' stroke-width='2.2' stroke-linecap='round' "
         "stroke-linejoin='round'/%3e%3c/svg%3e\")")

VARS = {
    # page and text
    'body_background_fill': '#05070d',
    'body_text_color': TEXT,
    'body_text_color_subdued': TEXT_MUTED,
    'body_text_size': '14px',
    'background_fill_primary': '#0a0f1c',
    'background_fill_secondary': '#0e1424',
    'border_color_primary': LINE,
    'border_color_accent': ACCENT,
    'border_color_accent_subdued': 'rgba(34, 211, 238, 0.35)',
    'color_accent': ACCENT,
    'color_accent_soft': 'rgba(34, 211, 238, 0.12)',
    'link_text_color': '#67e8f9',
    'link_text_color_hover': '#a5f3fc',
    'link_text_color_active': '#a5f3fc',
    'link_text_color_visited': '#c4b5fd',
    'code_background_fill': '#0b1222',
    'prose_text_size': '14px',
    'shadow_drop': '0 6px 18px -6px rgba(0, 0, 0, 0.55)',
    'shadow_drop_lg': '0 18px 48px -16px rgba(0, 0, 0, 0.7)',
    'shadow_spread': '3px',
    'layout_gap': '16px',
    'form_gap_width': '0px',
    'container_radius': '20px',
    'embed_radius': '20px',
    # blocks
    'block_background_fill': 'rgba(14, 20, 36, 0.55)',
    'block_border_color': LINE,
    'block_border_width': '1px',
    'block_radius': '16px',
    'block_shadow': 'none',
    'block_padding': '14px',
    'block_label_background_fill': 'rgba(5, 8, 15, 0.72)',
    'block_label_border_color': LINE,
    'block_label_border_width': '1px',
    'block_label_text_color': TEXT_MUTED,
    'block_label_text_size': '12px',
    'block_label_text_weight': '600',
    'block_label_padding': '4px 10px',
    'block_label_radius': '999px',
    'block_label_right_radius': '999px',
    'block_label_margin': '10px',
    'block_label_shadow': 'none',
    'block_title_background_fill': 'transparent',
    'block_title_border_width': '0px',
    'block_title_text_color': '#d5dce8',
    'block_title_text_size': '13px',
    'block_title_text_weight': '600',
    'block_title_padding': '0',
    'block_title_radius': '0',
    'block_info_text_color': TEXT_HELP,
    'block_info_text_size': '12.5px',
    'panel_background_fill': 'transparent',
    'panel_border_color': LINE,
    'panel_border_width': '0px',
    'section_header_text_size': '13.5px',
    'section_header_text_weight': '600',
    'accordion_text_color': TEXT,
    # inputs
    'input_background_fill': 'rgba(2, 6, 23, 0.55)',
    'input_background_fill_hover': 'rgba(2, 6, 23, 0.7)',
    'input_background_fill_focus': 'rgba(2, 6, 23, 0.8)',
    'input_border_color': 'rgba(148, 163, 184, 0.2)',
    'input_border_color_hover': LINE_STRONG,
    'input_border_color_focus': ACCENT,
    'input_border_width': '1px',
    'input_padding': '10px 12px',
    'input_placeholder_color': '#6f7d93',
    'input_radius': '12px',
    'input_shadow': 'none',
    'input_shadow_focus': '0 0 0 3px rgba(34, 211, 238, 0.18)',
    'input_text_size': '14px',
    'checkbox_background_color': 'rgba(2, 6, 23, 0.6)',
    'checkbox_background_color_hover': 'rgba(2, 6, 23, 0.8)',
    'checkbox_background_color_focus': 'rgba(2, 6, 23, 0.8)',
    'checkbox_background_color_selected': ACCENT,
    'checkbox_border_color': 'rgba(148, 163, 184, 0.45)',
    'checkbox_border_color_hover': 'rgba(148, 163, 184, 0.7)',
    'checkbox_border_color_focus': ACCENT,
    'checkbox_border_color_selected': ACCENT,
    'checkbox_border_radius': '6px',
    'checkbox_border_width': '1px',
    'checkbox_check': CHECK,
    'checkbox_shadow': 'none',
    'checkbox_label_background_fill': 'rgba(255, 255, 255, 0.03)',
    'checkbox_label_background_fill_hover': 'rgba(255, 255, 255, 0.06)',
    'checkbox_label_background_fill_selected': 'rgba(34, 211, 238, 0.12)',
    'checkbox_label_border_color': LINE,
    'checkbox_label_border_color_hover': LINE_STRONG,
    'checkbox_label_border_color_selected': 'rgba(34, 211, 238, 0.55)',
    'checkbox_label_border_width': '1px',
    'checkbox_label_gap': '8px',
    'checkbox_label_padding': '8px 14px',
    'checkbox_label_shadow': 'none',
    'checkbox_label_text_color': '#cdd6e3',
    'checkbox_label_text_color_selected': '#ecfeff',
    'checkbox_label_text_size': '13.5px',
    'slider_color': ACCENT,
    'loader_color': ACCENT,
    'stat_background_fill': GRADIENT,
    # tables
    'table_border_color': 'rgba(148, 163, 184, 0.12)',
    'table_even_background_fill': 'rgba(255, 255, 255, 0.018)',
    'table_odd_background_fill': 'transparent',
    'table_radius': '12px',
    'table_row_focus': 'rgba(34, 211, 238, 0.10)',
    'table_text_color': '#dbe3ef',
    # buttons
    'button_border_width': '1px',
    'button_transition': 'transform .25s cubic-bezier(.2,.8,.2,1), box-shadow .25s cubic-bezier(.2,.8,.2,1), '
                         'background-color .25s ease, border-color .25s ease, color .25s ease',
    'button_transform_hover': 'translateY(-1px)',
    'button_transform_active': 'translateY(0) scale(.98)',
    'button_large_padding': '14px 22px',
    'button_large_radius': '16px',
    'button_large_text_size': '16px',
    'button_large_text_weight': '650',
    'button_medium_padding': '9px 16px',
    'button_medium_radius': '12px',
    'button_medium_text_size': '14px',
    'button_medium_text_weight': '600',
    'button_small_padding': '7px 12px',
    'button_small_radius': '10px',
    'button_small_text_size': '13px',
    'button_small_text_weight': '600',
    'button_primary_background_fill': GRADIENT,
    'button_primary_background_fill_hover': GRADIENT,
    'button_primary_border_color': 'rgba(255, 255, 255, 0.10)',
    'button_primary_border_color_hover': 'rgba(255, 255, 255, 0.22)',
    'button_primary_text_color': '#06101c',
    'button_primary_text_color_hover': '#06101c',
    'button_primary_shadow': '0 12px 32px -14px rgba(129, 140, 248, 0.8)',
    'button_primary_shadow_hover': '0 16px 40px -14px rgba(129, 140, 248, 0.95)',
    'button_primary_shadow_active': '0 6px 18px -10px rgba(129, 140, 248, 0.9)',
    'button_secondary_background_fill': 'rgba(255, 255, 255, 0.045)',
    'button_secondary_background_fill_hover': 'rgba(255, 255, 255, 0.085)',
    'button_secondary_border_color': 'rgba(148, 163, 184, 0.2)',
    'button_secondary_border_color_hover': 'rgba(148, 163, 184, 0.38)',
    'button_secondary_text_color': '#dbe3ef',
    'button_secondary_text_color_hover': '#ffffff',
    'button_secondary_shadow': 'none',
    'button_secondary_shadow_hover': '0 8px 20px -12px rgba(0, 0, 0, 0.8)',
    'button_cancel_background_fill': 'rgba(248, 113, 113, 0.12)',
    'button_cancel_background_fill_hover': 'rgba(248, 113, 113, 0.2)',
    'button_cancel_border_color': 'rgba(248, 113, 113, 0.4)',
    'button_cancel_text_color': '#fecaca',
    # errors
    'error_background_fill': 'rgba(248, 113, 113, 0.10)',
    'error_border_color': 'rgba(248, 113, 113, 0.45)',
    'error_text_color': '#fecaca',
    'error_icon_color': '#f87171',
}


def make_theme():
    """gr.themes.Base with the variables above, the same for light and dark mode."""
    import gradio as gr
    theme = gr.themes.Base(primary_hue=gr.themes.colors.cyan, secondary_hue=gr.themes.colors.violet,
                           neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_lg,
                           font=FONT, font_mono=FONT_MONO)
    import inspect
    allowed = set(inspect.signature(theme.set).parameters)
    values = {k: v for k, v in VARS.items() if k in allowed}
    values.update({f'{k}_dark': v for k, v in VARS.items() if f'{k}_dark' in allowed})
    return theme.set(**values)


# ---------------------------------------------------------------- static assets (rsa/gui/static/)

def _read(name: str) -> str:
    with open(os.path.join(STATIC_DIR, name), encoding='utf-8') as f:
        return f.read()


def css() -> str:
    """The stylesheet passed to launch(css=...): style.css, then thermal.css (the Thermal tab's additions)."""
    return _read('style.css') + '\n' + _read('thermal.css')


def js() -> str:
    """The optional motion script passed to launch(js=...): an arrow function Gradio calls once."""
    return _read('app.js').strip()


def head() -> str:
    """Extra <head> tags (no network): dark color scheme for native controls and the browser chrome, and
    head.css as a raw <style>. The at-rules live there because Gradio rewrites launch(css=...): it keeps
    media blocks only in a container-scoped form and drops @property and @supports."""
    return ('<meta name="color-scheme" content="dark">'
            '<meta name="theme-color" content="#05070d">'
            f'<style id="rsa-head-css">{_read("head.css")}</style>')
