"""
Colorblind check of scripts/figure_style.py's model palette.

Simulates deuteranopia, protanopia and tritanopia (Machado et al. 2009, severity 1.0, applied in linear RGB),
then reports the minimum pairwise CIELAB distance (Delta E76) among (a) the four main models and (b) all six
colors. Delta E >= ~20 is comfortably distinguishable for filled marks; the figures also use markers / panel
titles so color is never the only cue. Writes results/palette_cvd_check.png and prints the table.

    python scripts/check_palette_cvd.py
"""
import itertools
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figure_style import MODEL_COLORS, MODEL_ORDER

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = {  # Machado, Oliveira, Fernandes (2009), severity 1.0
    "normal": np.eye(3),
    "deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    "tritanopia": np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}


def hex2rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0


def to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def lab(rgb):
    lin = to_lin(rgb)
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ lin
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def simulate(h, kind):
    return to_srgb(M[kind] @ to_lin(hex2rgb(h)))


def main():
    names = list(MODEL_COLORS)
    out = []
    for kind in M:
        sim = {n: simulate(MODEL_COLORS[n], kind) for n in names}
        for label, sub in (("4 main models", MODEL_ORDER), ("all 6 colors", names)):
            d = [(np.linalg.norm(lab(sim[a]) - lab(sim[b])), a, b) for a, b in itertools.combinations(sub, 2)]
            dmin = min(d)
            out.append(f"{kind:13s} {label:14s} min Delta E = {dmin[0]:5.1f}  (closest pair: {dmin[1]} / {dmin[2]})")
    print("\n".join(out))
    fig, axes = plt.subplots(len(M), 1, figsize=(6.5, 2.4))
    for ax, kind in zip(axes, M):
        for i, n in enumerate(names):
            ax.add_patch(plt.Rectangle((i, 0), 0.92, 1, color=simulate(MODEL_COLORS[n], kind)))
            if kind == "normal":
                ax.text(i + 0.46, 1.15, n.replace("Attention-", "Att.-"), ha="center", fontsize=6.5)
        ax.set_xlim(0, len(names)); ax.set_ylim(0, 1); ax.axis("off")
        ax.text(-0.1, 0.5, kind, ha="right", va="center", fontsize=7)
    fig.savefig(os.path.join(ROOT, "results", "palette_cvd_check.png"), dpi=200, bbox_inches="tight")
    open(os.path.join(ROOT, "results", "palette_cvd_check.txt"), "w").write("\n".join(out))


if __name__ == "__main__":
    main()
