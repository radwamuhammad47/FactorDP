"""Single-column version of Fig. 7 (b, c): how far each expert moves the planned tool path, against how far the
post / duct is still ahead of the tool. Data from expert_influence.py --run (data/influence_OL.json). CPU only.
  .venv_rs/bin/python method_figures/scripts/fig7_compact.py
"""
import json
import os

import numpy as np

from figstyle import COL, GRID, MUTED, ROOT, save, setup


def main():
    import matplotlib.pyplot as plt
    setup()
    eps = json.load(open(os.path.join(ROOT, "data", "influence_OL.json")))
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.12), sharey=True, gridspec_kw=dict(wspace=0.12))
    bins = np.linspace(-30, 30, 25)
    c = 0.5 * (bins[1:] + bins[:-1])
    for ax, ref, title in ((axes[0], "post", "(a) post"), (axes[1], "duct", "(b) duct")):
        for key, col, lab in (("infl_O", COL["O"], r"without $\epsilon_{\rm O}$"),
                              ("infl_L", COL["L"], r"without $\epsilon_{\rm L}$")):
            d, v = [], []
            for e in eps:
                tl = np.array(e["tool"])
                yf = e[ref][1] if ref == "post" else e[ref][0]
                d.append((tl[:, 1] - yf) * 100)          # > 0: fixture still ahead of the tool
                v.append(np.array(e[key]))
            d, v = np.concatenate(d), np.concatenate(v)
            idx = np.digitize(d, bins)
            stat = lambda f: np.array([f(v[idx == i]) if (idx == i).sum() > 5 else np.nan
                                       for i in range(1, len(bins))])
            ax.plot(c, stat(np.median), color=col, lw=1.3, label=lab)
            ax.fill_between(c, stat(lambda x: np.percentile(x, 25)), stat(lambda x: np.percentile(x, 75)),
                            color=col, alpha=0.15, lw=0)
        ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.set_xlim(-30, 30)
        ax.set_xticks([-20, 0, 20])
        ax.set_xlabel(f"{ref} ahead of the tool (cm)", labelpad=1)
        ax.set_title(title, loc="left", pad=1)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.text(0.97, 0.5, "passed" if False else "", transform=ax.transAxes)
    axes[0].set_ylabel("plan shift (cm)", labelpad=1)
    axes[0].text(-29, axes[0].get_ylim()[1] * 0.97, "passed", fontsize=5.5, color=MUTED, va="top")
    axes[0].text(29, axes[0].get_ylim()[1] * 0.97, "ahead", fontsize=5.5, color=MUTED, va="top", ha="right")
    axes[1].legend(loc="upper right", handlelength=1.2, borderaxespad=0.1)
    save(fig, "fig7_influence_compact")


if __name__ == "__main__":
    main()
