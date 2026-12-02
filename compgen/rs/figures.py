"""Paper figures for WorkcellAssembly (results/rs/figs/, PDF + PNG):
  scaling.*    success vs number of rules (singles, unseen pairs, test 3- and 4-rule), both splits
  retention.*  ATOM-Bench-style retention (composition / single-rule success) next to ATOM-Bench's numbers
  pairs.*      per-pair success, ours vs Diffusion Policy (k0), diagonal = single rules

  python -m compgen.rs.figures
"""
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .rules import SHORT  # noqa: E402
from .train import DEV_PAIRS, RESULTS, TRAIN_PAIRS  # noqa: E402

OUT = os.path.join(RESULTS, "figs")
SEEDS = (0, 1, 2)
# categorical slots 1-4 of the reference palette (fixed order), with a marker as secondary encoding
MODELS = [("factorized_unet", "FactorDP (ours)", "#2a78d6", "o"),
          ("dp_unet", "Diffusion Policy", "#eb6834", "s"),
          ("dp_unet_local", "DP + features", "#1baf7a", "^"),
          ("smolvla", "SmolVLA", "#eda100", "D")]
# ATOM-Bench (arXiv 2606.16826), Franka single-arm track, Table 2: atomic score AS -> composition success
ATOM = [(r"$\pi_{0.5}$", 0.833, 0.158), ("GR00T N1.6", 0.663, 0.033), ("SmolVLA", 0.333, 0.0)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Text is set by LaTeX in Times (the paper's font), so the PDFs embed only Type-1 fonts (RSS requirement).
# Each figure is drawn at the width it has in the paper, and no text is smaller than 7 pt (>= 6.8 pt when the
# letter-size paper is printed on A4). Under usetex a literal percent sign must be written as \\%.
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{times}\usepackage{amsmath}"
                     r"\DeclareMathSizes{7}{7}{6}{5}\DeclareMathSizes{7.5}{7.5}{6}{5}",
                     "font.family": "serif", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def _load(*p):
    p = os.path.join(RESULTS, *p)
    return json.load(open(p)) if os.path.exists(p) else None


def stats(model, split):
    """Per seed: singles, unseen pairs, test k3, test k4, and the 6 pairs held out in k9 (DEV_PAIRS)."""
    rows = []
    for s in SEEDS:
        d = _load("vla" if model == "smolvla" else "", f"{model}_{split}_s{s}.json")
        t = _load("test", f"{model}_{split}_s{s}.json")
        if d is None or t is None:
            continue
        r = d["results"]
        unseen = DEV_PAIRS if split == "k9" else DEV_PAIRS + TRAIN_PAIRS
        rows.append([np.mean([r[c]["success"] for c in SHORT]), np.mean([r[c]["success"] for c in unseen]),
                     t["by_size"]["3"], t["by_size"]["4"], np.mean([r[c]["success"] for c in DEV_PAIRS])])
    return np.array(rows)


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


def _save(fig, name):
    text_ticks(fig)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    # PNG preview rasterised from the PDF (matplotlib's own PNG path for usetex text needs dvipng)
    subprocess.run(["pdftoppm", "-png", "-r", "220", "-singlefile", os.path.join(OUT, f"{name}.pdf"),
                    os.path.join(OUT, name)], check=True)


def scaling():
    titles = {"k0": "Trained on single constraints only", "k9": "Trained on single constraints + 9 pairs"}
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.3), sharey=True)
    for ax, split in zip(axes, ("k0", "k9")):
        singles = {}
        for m, label, col, mk in MODELS:
            st = stats(m, split)
            if not len(st):
                continue
            mu, sd = st.mean(0)[:4], st.std(0)[:4]
            x = np.arange(1, 5)
            ax.plot(x, mu, color=col, lw=1.6, marker=mk, ms=4.5, label=label + ("" if len(st) > 1 else " (1 seed)"),
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
            ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
            singles[label] = mu[0]
            if split == "k0" and m != "smolvla":
                # the 6 pairs held out in k9, so the two panels can be compared on the same pairs (open marker)
                ax.plot(2, st[:, 4].mean(), marker=mk, ms=4.5, mfc="white", mec=col, mew=1.1, ls="none", zorder=4)
        # single-constraint success, labelled left of x = 1; labels pushed apart where they would overlap
        ys = sorted(singles.items(), key=lambda kv: -kv[1])
        pos = []
        for _, v in ys:
            pos.append(min(v, pos[-1] - 0.05) if pos else v)
        for (_, v), yl in zip(ys, pos):
            ax.text(0.86, yl, f"{v:.2f}", ha="right", va="center", color=INK, fontsize=7)
        pairs_lbl = "2\n(15 unseen)" if split == "k0" else "2\n(6 held out)"
        ax.set_xticks(range(1, 5), ["1", pairs_lbl, "3\n(test)", "4\n(test)"])
        ax.set_xlim(0.45, 4.2)
        ax.set_xlabel("Number of active constraints")
        ax.set_title(titles[split], color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("Success rate")
    axes[0].annotate("open: the 6 pairs\nheld out on the right", xy=(2.08, 0.23), xytext=(2.35, 0.36), fontsize=7,
                     color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.1), columnspacing=1.2)
    _save(fig, "scaling")


def retention():
    """k0 (no compositions in training), the setting ATOM-Bench measures."""
    fig, ax = plt.subplots(figsize=(3.0, 2.45))
    names, pair, k3, cols = [], [], [], []
    for m, label, col, _ in MODELS:
        st = stats(m, "k0")
        if not len(st):
            continue
        names.append(label)
        pair.append(np.mean(st[:, 1] / np.maximum(st[:, 0], 1e-9)))
        k3.append(np.mean(st[:, 2] / np.maximum(st[:, 0], 1e-9)))
        cols.append(col)
    y = np.arange(len(names))
    ax.barh(y - 0.19, pair, 0.36, color=cols, edgecolor="white", lw=1)
    ax.barh(y + 0.19, k3, 0.36, color=cols, alpha=0.45, edgecolor="white", lw=1, hatch="////")
    for i in range(len(names)):
        if names[i].startswith("SmolVLA"):
            ax.text(0.01, y[i], "n/a (singles .03, compositions 0)", va="center", fontsize=7, color=MUTED)
            continue
        ax.text(pair[i] + 0.01, y[i] - 0.19, f"{pair[i]:.2f} pairs", va="center", fontsize=7, color=INK)
        ax.text(k3[i] + 0.01, y[i] + 0.19, f"{k3[i]:.2f} triples", va="center", fontsize=7, color=INK)
    ya = np.arange(len(names) + 0.6, len(names) + 0.6 + len(ATOM))
    for yy, (n, a, c) in zip(ya, ATOM):
        ax.barh(yy, c / a, 0.36, color="#9a9994", edgecolor="white", lw=1)
        ax.text(c / a + 0.01, yy, f"{c / a:.2f} ({a:.2f} to {c:.2f})" if c else f"0 ({a:.2f} to 0)", va="center", fontsize=7, color=INK)
    ax.set_yticks(list(y) + list(ya), names + [f"{n} (ATOM)*" for n, _, _ in ATOM])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("Retention = composition SR / single-constraint SR")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.text(1.0, -0.2, "*real Franka, semantic compositions",
            transform=ax.transAxes, fontsize=7, color=MUTED, va="top", ha="right")
    _save(fig, "retention")


def pairs():
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95))
    for ax, (m, label, _, _) in zip(axes, MODELS[:2]):
        M = np.zeros((6, 6))
        for s in SEEDS:
            r = _load("", f"{m}_k0_s{s}.json")["results"]
            for i, a in enumerate(SHORT):
                for j, b in enumerate(SHORT):
                    c = a if i == j else "".join(sorted(a + b, key=SHORT.index))
                    M[i, j] += r[c]["success"] / len(SEEDS)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                v = f"{M[i, j]:.2f}".lstrip("0") if M[i, j] < 1 else "1"
                ax.text(j, i, rf"\textbf{{{v}}}" if i == j else v, ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] > 0.55 else INK)
        ax.set_xticks(range(6), list(SHORT))
        ax.set_yticks(range(6), list(SHORT))
        ax.set_title(label, color=INK, loc="left")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.03)
    cb.set_label("Success rate", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    _save(fig, "pairs")


def main():
    scaling()
    retention()
    pairs()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
