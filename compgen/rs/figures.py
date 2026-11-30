"""Paper figures for WorkcellAssembly (results/rs/figs/, PDF + PNG):
  scaling.*    success vs number of rules (singles, unseen pairs, test 3- and 4-rule), both splits
  retention.*  ATOM-Bench-style retention (composition / single-rule success) next to ATOM-Bench's numbers
  pairs.*      per-pair success, ours vs Diffusion Policy (k0), diagonal = single rules

  python -m compgen.rs.figures
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .rules import SHORT  # noqa: E402
from .train import DEV_PAIRS, RESULTS, TRAIN_PAIRS  # noqa: E402

OUT = os.path.join(RESULTS, "figs")
SEEDS = (0, 1, 2)
# categorical slots 1-4 of the reference palette (fixed order), with a marker as secondary encoding
MODELS = [("factorized_unet", "Ours (factorized)", "#2a78d6", "o"),
          ("dp_unet", "Diffusion Policy", "#eb6834", "s"),
          ("dp_unet_local", "DP + rule features", "#1baf7a", "^"),
          ("smolvla", "SmolVLA (fine-tuned)", "#eda100", "D")]
# ATOM-Bench (arXiv 2606.16826), Franka single-arm track, Table 2: atomic score AS -> composition success
ATOM = [("π0.5", 0.833, 0.158), ("GR00T N1.6", 0.663, 0.033), ("SmolVLA", 0.333, 0.0)]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def _load(*p):
    p = os.path.join(RESULTS, *p)
    return json.load(open(p)) if os.path.exists(p) else None


def stats(model, split):
    """Per seed: singles, unseen pairs, test k3, test k4."""
    rows = []
    for s in SEEDS:
        d = _load("vla" if model == "smolvla" else "", f"{model}_{split}_s{s}.json")
        t = _load("test", f"{model}_{split}_s{s}.json")
        if d is None or t is None:
            continue
        r = d["results"]
        unseen = DEV_PAIRS if split == "k9" else DEV_PAIRS + TRAIN_PAIRS
        rows.append([np.mean([r[c]["success"] for c in SHORT]), np.mean([r[c]["success"] for c in unseen]),
                     t["by_size"]["3"], t["by_size"]["4"]])
    return np.array(rows)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def scaling():
    titles = {"k0": "Trained on single rules only", "k9": "Trained on single rules + 9 pairs"}
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True)
    for ax, split in zip(axes, ("k0", "k9")):
        for m, label, col, mk in MODELS:
            st = stats(m, split)
            if not len(st):
                continue
            mu, sd = st.mean(0), st.std(0)
            x = np.arange(1, 5)
            ax.plot(x, mu, color=col, lw=2, marker=mk, ms=5, label=label + ("" if len(st) > 1 else " (1 seed)"),
                    markeredgecolor="white", markeredgewidth=1, zorder=3)
            ax.fill_between(x, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
            ax.annotate(f"{mu[0]:.2f}", (1, mu[0]), xytext=(-6, 0), textcoords="offset points", ha="right",
                        va="center", color=INK, fontsize=7)
        ax.set_xticks(range(1, 5), ["1", "2\n(unseen)", "3\n(test)", "4\n(test)"])
        ax.set_xlim(0.6, 4.2)
        ax.set_xlabel("Number of active rules")
        ax.set_title(titles[split], fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("Success rate")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.08))
    _save(fig, "scaling")


def retention():
    """k0 (no compositions in training), the setting ATOM-Bench measures."""
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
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
            ax.text(0.01, y[i], "n/a (singles 0.03, compositions 0)", va="center", fontsize=6.5, color=MUTED)
            continue
        ax.text(pair[i] + 0.01, y[i] - 0.19, f"{pair[i]:.2f} pairs", va="center", fontsize=6.5, color=INK)
        ax.text(k3[i] + 0.01, y[i] + 0.19, f"{k3[i]:.2f} triples", va="center", fontsize=6.5, color=INK)
    ya = np.arange(len(names) + 0.6, len(names) + 0.6 + len(ATOM))
    for yy, (n, a, c) in zip(ya, ATOM):
        ax.barh(yy, c / a, 0.36, color="#9a9994", edgecolor="white", lw=1)
        ax.text(c / a + 0.01, yy, f"{c / a:.2f} ({a:.2f}→{c:.2f})" if c else f"0 ({a:.2f}→0)", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(list(y) + list(ya), names + [f"{n} (ATOM)*" for n, _, _ in ATOM])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("Retention = composition SR / single-rule SR")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.text(-0.02, -0.22, "*reported on a real Franka, semantic compositions",
            transform=ax.transAxes, fontsize=6, color=MUTED, va="top", ha="right")
    _save(fig, "retention")


def pairs():
    fig, axes = plt.subplots(1, 2, figsize=(6, 2.8))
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
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] > 0.55 else INK, fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(6), list(SHORT))
        ax.set_yticks(range(6), list(SHORT))
        ax.set_title(label + " (k0, 3 seeds)", fontsize=8, color=INK, loc="left")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="Success rate (diagonal: single rule)")
    _save(fig, "pairs")


def main():
    scaling()
    retention()
    pairs()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
