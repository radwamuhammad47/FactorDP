"""Shared matplotlib style for the method figures: text set by LaTeX in Times (the paper's font), so the PDFs
embed only Type-1 fonts (RSS requirement); the same ink/grid colours as the paper's result figures, and the
fixed constraint colours used in the TikZ figures (O blue, L orange, G aqua, I yellow, Y magenta, F green;
base grey). Sizes are chosen so that every label is >= 6.5 pt in the paper, i.e. >= 6.3 pt when the letter-size
paper is printed on A4. Under usetex, a literal percent sign must be written as \\%."""
import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"base": "#5f6b7a", "O": "#2a78d6", "L": "#eb6834", "G": "#1baf7a", "I": "#eda100", "Y": "#e87ba4",
       "F": "#008300", "good": "#0ca30c", "bad": "#d03b3b"}
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def setup():
    plt.rcParams.update({
        "text.usetex": True, "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}"
                     r"\DeclareMathSizes{7}{7}{6}{5}\DeclareMathSizes{7.5}{7.5}{6}{5}",
        "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "legend.fontsize": 7, "legend.frameon": False, "axes.titlepad": 3, "savefig.dpi": 300})


def text_ticks(fig):
    """Numeric tick labels as plain text, so they are set in Times like every other label (matplotlib's
    default under usetex is math mode, i.e. Computer Modern digits). Minus sign: Times' own (\\textminus)."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if not isinstance(axis.get_major_formatter(), ScalarFormatter):
                continue
            locs = [v for v in axis.get_majorticklocs()]
            dec = max([len(f"{abs(v):.6g}".split(".")[1]) if "." in f"{abs(v):.6g}" else 0 for v in locs] or [0])
            axis.set_major_formatter(FuncFormatter(
                lambda v, _, d=dec: ("\\textminus " if v < -1e-12 else "") + f"{abs(v):.{d}f}"))


def save(fig, name):
    """Vector PDF for the paper; the PNG preview is rasterised from that PDF."""
    text_ticks(fig)
    pdf, png = os.path.join(ROOT, "pdf", name + ".pdf"), os.path.join(ROOT, "png", name)
    os.makedirs(os.path.dirname(pdf), exist_ok=True)
    os.makedirs(os.path.dirname(png), exist_ok=True)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", pdf, png], check=True)
