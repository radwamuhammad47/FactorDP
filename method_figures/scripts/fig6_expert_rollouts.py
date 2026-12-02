"""Fig. 6: what each expert contributes, in closed loop. The trained FactorDP (k0, seed 0; trained on single
constraints only) is run in one post + duct scene with the constraint mask overridden, so the noise
prediction sums only some experts. Data from expert_rollouts.py (CPU):
  (a-d) tool paths, top and side view, 6 sampling seeds per condition, scene 7000004;
  (e)   outcomes over 24 development scenes x 2 seeds per condition (worst contact per episode).
  .venv_rs/bin/python method_figures/scripts/fig6_expert_rollouts.py
"""
import json
import os
from collections import Counter

import numpy as np
from matplotlib.patches import Circle, Rectangle

from figstyle import COL, GRID, INK, MUTED, ROOT, save, setup

DATA = os.path.join(ROOT, "data")
TZ, POST_R, POST_H, DUCT_HALF_Y, DUCT_HALF_X, Z_CEIL = 0.82, 0.03, 0.21, 0.025, 0.30, 0.20
CONDS = [("", "base only", r"$\epsilon_0$"), ("O", "base + O", r"$\epsilon_0+\epsilon_{\rm O}$"),
         ("L", "base + L", r"$\epsilon_0+\epsilon_{\rm L}$"), ("OL", "base + O + L", r"$\epsilon_0+\epsilon_{\rm O}+\epsilon_{\rm L}$")]


def outcome(ev):
    if ev["success"]:
        return "success"
    wp = ev.get("worst_pair") or []
    if ev["max_path_force"] > 0.5 and any("post" in w for w in wp):
        return "post"
    if ev["max_path_force"] > 0.5 and any("duct" in w for w in wp):
        return "duct"
    return "other"


def main():
    import matplotlib.pyplot as plt
    setup()
    roll = json.load(open(os.path.join(DATA, "rollouts_OL_7000004.json")))
    stats = json.load(open(os.path.join(DATA, "stats_OL.json")))
    fig = plt.figure(figsize=(7.16, 2.55))
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 1.25], height_ratios=[1, 0.82], wspace=0.08, hspace=0.12)
    e0 = roll[0]
    post, duct, peg, nut0 = np.array(e0["post"]), np.array(e0["duct"]), np.array(e0["peg_p"]), np.array(e0["nut"][0])
    u = lambda y: -y          # horizontal axis: distance along the cell (nut on the left, peg on the right)
    for j, (m, name, eq) in enumerate(CONDS):
        top, side = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j])
        # fixtures, top view (horizontal: -y, vertical: x)
        top.add_patch(Circle((u(post[1]), post[0]), POST_R, fc="#c9c8c3", ec=MUTED, lw=0.5, zorder=1))
        top.add_patch(Rectangle((u(duct[0]) - DUCT_HALF_Y, -DUCT_HALF_X), 2 * DUCT_HALF_Y, 2 * DUCT_HALF_X,
                                fc=COL["L"], alpha=0.25, ec=COL["L"], lw=0.5, zorder=1))
        top.add_patch(Rectangle((u(peg[1]) - 0.021, peg[0] - 0.021), 0.042, 0.042, fc="#c9c8c3", ec=MUTED, lw=0.5))
        top.plot(u(nut0[1]), nut0[0], "s", ms=3, mfc="white", mec=MUTED, mew=0.6)
        # side view (horizontal: -y, vertical: height above the table, cm)
        side.add_patch(Rectangle((u(post[1]) - POST_R, 0), 2 * POST_R, POST_H * 100, fc="#c9c8c3", ec=MUTED, lw=0.5))
        side.add_patch(Rectangle((u(duct[0]) - DUCT_HALF_Y, 0), 2 * DUCT_HALF_Y, duct[1] * 100, fc=COL["L"], alpha=0.25,
                                 ec=COL["L"], lw=0.5))
        side.add_patch(Rectangle((u(peg[1]) - 0.021, 0), 0.042, 10, fc="#c9c8c3", ec=MUTED, lw=0.5))
        side.axhline(Z_CEIL * 100, color=COL["bad"], lw=0.6, ls=(0, (3, 2)), alpha=0.7)
        eps = [e for e in roll if e["mask"] == m]
        for e in eps:
            t = np.array(e["tool"])
            okk = e["eval"]["success"]
            col, a, lw = (INK, 0.9, 0.9) if okk else (COL["bad"], 0.55, 0.7)
            top.plot(u(t[:, 1]), t[:, 0], color=col, alpha=a, lw=lw, zorder=3)
            side.plot(u(t[:, 1]), (t[:, 2] - TZ) * 100, color=col, alpha=a, lw=lw, zorder=3)
        n_ok = sum(e["eval"]["success"] for e in eps)
        top.set_title(f"({'abcd'[j]}) {name}" + f"\\quad {n_ok}/{len(eps)}", loc="left")
        for ax in (top, side):
            ax.set_xlim(-0.33, 0.33)
            ax.set_xticks([])
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        top.set_ylim(-0.24, 0.16)
        top.set_aspect("equal")
        side.set_ylim(0, 23)
        top.set_yticks([])
        if j == 0:
            side.set_ylabel("tool height (cm)")
            side.set_yticks([0, 10, 20])
            top.text(u(post[1]), post[0] + 0.045, "post", ha="center", fontsize=7, color=MUTED)
            top.text(u(duct[0]) + 0.035, -0.215, "duct", ha="left", fontsize=7, color=COL["L"])
            top.text(u(nut0[1]), nut0[0] - 0.05, "nut", ha="center", fontsize=7, color=MUTED)
            top.text(u(peg[1]), peg[0] + 0.035, "peg", ha="center", fontsize=7, color=MUTED)
            side.text(-0.32, Z_CEIL * 100 + 0.6, "gantry limit", fontsize=7, color=COL["bad"])
            top.set_ylabel("top view")
        else:
            side.set_yticklabels([])
            side.set_yticks([0, 10, 20])
        side.set_xlabel("nut to peg")

    # (e) outcomes over scenes
    ax = fig.add_subplot(gs[:, 4])
    cats = [("success", "success", COL["good"]), ("post", "worst contact: post", COL["O"]),
            ("duct", "worst contact: duct", COL["L"]), ("other", "other failure", "#c9c8c3")]
    for i, (m, name, eq) in enumerate(CONDS):
        c = Counter(outcome(e["eval"]) for e in stats if e["mask"] == m)
        n = sum(c.values())
        left = 0
        for k, lab, col in cats:
            w = c[k] / n
            ax.barh(i, w, left=left, color=col, height=0.62, edgecolor="white", lw=1)
            if w >= 0.15:          # narrower segments: no room for a 7 pt label
                ax.text(left + w / 2, i, f"{100 * w:.0f}\\%", ha="center", va="center", fontsize=7,
                        color="white" if k in ("success", "post") else INK)
            left += w
    ax.set_yticks(range(4))
    ax.set_yticklabels([name for _, name, _ in CONDS])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xticklabels(["0", "50\\%", "100\\%"])
    ax.yaxis.tick_right()
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    n_sc = len({e["scene"] for e in stats})
    ax.set_title(f"(e) {n_sc} scenes \\texttimes{{}} 2 seeds", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=col) for _, _, col in cats]
    ax.legend(handles, [lab for _, lab, _ in cats], loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2,
              fontsize=7, handlelength=1, columnspacing=0.6)
    lines = [plt.Line2D([], [], color=INK, lw=0.9), plt.Line2D([], [], color=COL["bad"], lw=0.7, alpha=0.6)]
    fig.legend(lines, ["successful rollout", "failed rollout (6 sampling seeds per panel; title: successes)"], loc="lower left", bbox_to_anchor=(0.12, -0.06),
               ncol=2, fontsize=7)
    save(fig, "fig6_expert_rollouts")


if __name__ == "__main__":
    main()
