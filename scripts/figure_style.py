"""
Shared figure style: ONE color (and marker) per model, imported by every figure script.

The four main models use the Okabe-Ito colors that Fig. 5 (F1 over 30 training seeds) already used. Two were
lightened slightly after the colorblind check (FNN #009E73 -> #2EB88A, Fusion-FNN #CC79A7 -> #E5A3C9; same hues),
which raises the worst-case simulated separation from Delta E 17.0 to 19.7. NARX and Fusion-NARX are unchanged. Okabe-Ito is a colorblind-safe categorical palette; scripts/check_palette_cvd.py
verifies it under deuteranopia / protanopia / tritanopia simulation. Models that appear only in tables or
heat-map figures (Attention-BiLSTM, LSTM classifier) get orange and dark gray so the mapping is complete.

Detection-outcome colors (Fig. 3) are deliberately NOT drawn from the model palette, so a color never means both
a model and an outcome in the same paper: red is reserved for missed detections only.
"""

MODEL_COLORS = {
    "NARX": "#0072B2",              # blue
    "Fusion-NARX": "#D55E00",       # vermillion
    "FNN": "#2EB88A",               # green (Okabe-Ito #009E73, lightened for colorblind separation)
    "Fusion-FNN": "#E5A3C9",        # pink (Okabe-Ito #CC79A7, lightened for colorblind separation)
    "Attention-BiLSTM": "#E69F00",  # orange
    "LSTM classifier": "#4D4D4D",   # dark gray (supervised upper bound, not a self-supervised estimator)
}

# Marker per model: a second, non-color cue wherever points are drawn
MODEL_MARKERS = {"NARX": "o", "Fusion-NARX": "s", "FNN": "^", "Fusion-FNN": "D",
                 "Attention-BiLSTM": "v", "LSTM classifier": "P"}

NEUTRAL_DARK = "#222222"   # reference lines, thresholds, "actual" signal
NEUTRAL_MID = "#6B6B6B"
OUTCOME = {"TP": "#000000", "FP": "#E69F00", "FN": "#C62828"}   # Fig. 3: red = missed detections only
HIGHLIGHT_BASE_PAPER = "#222222"   # dashed line at the base paper's published 84.4% F1

MODEL_ORDER = ["NARX", "Fusion-NARX", "FNN", "Fusion-FNN"]   # same order as Tables I-III


def color(model: str) -> str:
    return MODEL_COLORS[model]


# ---------------------------------------------------------------------------------------------
# TTE submission style: serif text matching the manuscript, nothing below 8 pt at printed size.
# Figures are drawn at the IEEEtran text width (7.16 in) and included at width=\textwidth (scale 1.0),
# so the point sizes below are the printed sizes.
# ---------------------------------------------------------------------------------------------
TEXT_WIDTH_IN = 7.16
MIN_PT = 8


def apply_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "Times"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,          # embed TrueType so the PDF text stays selectable and sized
        "font.size": MIN_PT, "axes.labelsize": MIN_PT, "axes.titlesize": MIN_PT,
        "xtick.labelsize": MIN_PT, "ytick.labelsize": MIN_PT, "legend.fontsize": MIN_PT,
        "axes.linewidth": 0.7,
    })


def save_figure(fig, pdf_path, tif_path=None):
    """Vector PDF for the manuscript plus a separate 300 dpi RGB TIFF (no caption inside) for the final files."""
    import io
    import os
    fig.savefig(pdf_path)
    if tif_path:
        from PIL import Image
        os.makedirs(os.path.dirname(tif_path), exist_ok=True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, facecolor="white")
        buf.seek(0)
        Image.open(buf).convert("RGB").save(tif_path, dpi=(300, 300), compression="tiff_lzw")
