"""Aggregate results/*.json into a summary table and figures."""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env import NAMES, parse_combo
from .run import HELDOUT, RESULTS, SINGLES

LABEL = {"mono_mlp": "Monolithic MLP", "mono_tf": "Monolithic Transformer", "factorized": "Factorized (sum of experts)"}
COLOR = {"mono_mlp": "#8a8f98", "mono_tf": "#3b6fb6", "factorized": "#c8553d"}
ORDER = ["mono_mlp", "mono_tf", "factorized"]


def load():
    runs = []
    for f in glob.glob(os.path.join(RESULTS, "*_k*_s*.json")):
        with open(f) as fh:
            runs.append(json.load(fh))
    return runs


def mean_over(res, combos, key="success"):
    return float(np.mean([res[c][key] for c in combos])) if combos else float("nan")


def violation_rate(res, combos):
    """Fraction of (episode, active constraint) checks that failed, averaged over combos."""
    vals = []
    for c in combos:
        act = [NAMES[i] for i in parse_combo(c)]
        vals.append(np.mean([1 - res[c]["pass_" + a] for a in act]))
    return float(np.mean(vals))


def summarize(runs):
    agg = defaultdict(lambda: defaultdict(list))
    for r in runs:
        res, key = r["results"], (r["model"], r["k"])
        seen = r["train_pairs"]
        agg[key]["single"].append(mean_over(res, SINGLES))
        agg[key]["seen"].append(mean_over(res, seen))
        agg[key]["held"].append(mean_over(res, HELDOUT))
        agg[key]["triple"].append(res["OGA"]["success"])
        agg[key]["viol_held"].append(violation_rate(res, HELDOUT))
        agg[key]["viol_seen"].append(violation_rate(res, seen) if seen else float("nan"))
        agg[key]["goal_held"].append(mean_over(res, HELDOUT, "pass_goal"))
        agg[key]["lat_O"].append(r["latency_ms_per_chunk"]["O"])
        agg[key]["lat_OGA"].append(r["latency_ms_per_chunk"]["OGA"])
        for c in HELDOUT:
            agg[key]["held_" + c].append(res[c]["success"])
        agg[key]["params"].append(r["n_params"])
    return agg


def fmt(v):
    v = np.array(v, dtype=float)
    if np.all(np.isnan(v)):
        return "  n/a      "
    return f"{np.nanmean(v):.3f}±{np.nanstd(v):.3f}"


def main():
    runs = load()
    agg = summarize(runs)
    ks = sorted({k for _, k in agg})
    lines = []
    hdr = f"{'model':24s} {'k':>2s} {'n':>2s} {'singles':>12s} {'seen pairs':>12s} {'held pairs':>12s} {'held/seen':>9s} {'held triple':>12s} {'viol held':>12s} {'lat O ms':>9s} {'lat OGA ms':>10s}"
    lines.append(hdr)
    for m in ORDER:
        for k in ks:
            a = agg.get((m, k))
            if not a:
                continue
            ratio = np.nanmean(a["held"]) / np.nanmean(a["seen"]) if k else float("nan")
            lines.append(f"{LABEL[m]:24s} {k:2d} {len(a['held']):2d} {fmt(a['single'])} {fmt(a['seen'])} {fmt(a['held'])} "
                         f"{ratio:9.3f} {fmt(a['triple'])} {fmt(a['viol_held'])} {np.mean(a['lat_O']):9.1f} {np.mean(a['lat_OGA']):10.1f}")
    lines.append("")
    lines.append("Per held-out pair success at k=6 (mean over seeds):")
    for m in ORDER:
        a = agg.get((m, 6))
        if a:
            lines.append(f"  {LABEL[m]:24s} " + "  ".join(f"{c}={np.mean(a['held_' + c]):.3f}" for c in HELDOUT))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(RESULTS, "summary.txt"), "w") as f:
        f.write(txt + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for m in ORDER:
        kk = [k for k in ks if (m, k) in agg]
        for ax, key, title in [(axes[0], "held", "Held-out pairs: success"),
                               (axes[1], "triple", "Held-out triple (O+G+A): success")]:
            mu = [np.mean(agg[(m, k)][key]) for k in kk]
            sd = [np.std(agg[(m, k)][key]) for k in kk]
            ax.errorbar(kk, mu, yerr=sd, marker="o", capsize=3, color=COLOR[m], label=LABEL[m])
            ax.set_title(title)
        kk1 = [k for k in kk if k > 0]
        gap = [np.mean(agg[(m, k)]["seen"]) - np.mean(agg[(m, k)]["held"]) for k in kk1]
        axes[2].plot(kk1, gap, marker="o", color=COLOR[m], label=LABEL[m])
        axes[2].set_title("Generalization gap: seen − held-out pair success")
    for ax in axes:
        ax.set_xlabel("# training pairs (k)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("success rate")
    axes[0].set_ylim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[2].axhline(0, color="k", lw=0.8)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "sweep.png"), dpi=140)
    print("wrote", os.path.join(RESULTS, "sweep.png"))


if __name__ == "__main__":
    main()
