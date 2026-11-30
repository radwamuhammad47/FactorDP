"""Shared matplotlib style for the method figures: Times-compatible serif text (matches the RSS/IEEEtran
paper), the same ink/grid colours as the paper's result figures, and the fixed constraint colours used in the
TikZ figures (O blue, L orange, G aqua, I yellow, Y magenta, F green; base grey)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"base": "#5f6b7a", "O": "#2a78d6", "L": "#eb6834", "G": "#1baf7a", "I": "#eda100", "Y": "#e87ba4",
       "F": "#008300", "good": "#0ca30c", "bad": "#d03b3b"}
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
        "legend.fontsize": 6.5, "legend.frameon": False, "axes.titlepad": 3, "pdf.fonttype": 42,
        "savefig.dpi": 300})


def save(fig, name):
    os.makedirs(os.path.join(ROOT, "pdf"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "png"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "pdf", name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(ROOT, "png", name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)
