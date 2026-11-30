"""Plot rollouts of each model (k=6, seed 0) on held-out combinations."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .env import V_SLOW, ZONE_R, check, parse_combo, sample_episodes
from .models import DDPM, MODELS
from .run import ADIM, EVAL_SEED, RESULTS, rollout
from .analyze import COLOR, LABEL, ORDER

COMBOS = ["OG", "OA", "AS", "OGA"]
N_SHOW = 3


def draw_scene(ax, ep, i, combo):
    prm, act = ep["params"][i].cpu().numpy(), parse_combo(combo)
    if 0 in act:
        ax.add_patch(plt.Circle(prm[0, :2], prm[0, 2], color="k", alpha=0.25))
    if 1 in act:
        ax.add_patch(plt.Circle(prm[1, :2], 0.08, fill=False, ec="green", lw=1.5))
    if 2 in act:
        g = ep["g"][i].cpu().numpy()
        ax.plot([g[0] - 0.4 * prm[2, 0], g[0]], [g[1] - 0.4 * prm[2, 1], g[1]], "--", color="purple", lw=1.2)
    if 4 in act:
        ax.add_patch(plt.Circle(prm[4, :2], ZONE_R, color="orange", alpha=0.15))
    x0, g = ep["x0"][i].cpu().numpy(), ep["g"][i].cpu().numpy()
    ax.plot(*x0[:2], "ko", ms=4)
    ax.plot(*g, "k*", ms=9)


def main():
    device = "cuda"
    ddpm = DDPM(device=device)
    fig, axes = plt.subplots(len(COMBOS), len(ORDER), figsize=(4 * len(ORDER), 3.4 * len(COMBOS)))
    for col, m in enumerate(ORDER):
        model = MODELS[m](ADIM).to(device)
        model.load_state_dict(torch.load(os.path.join(RESULTS, f"{m}_k6_s0.pt")))
        model.eval()
        for row, combo in enumerate(COMBOS):
            ep = sample_episodes(N_SHOW, parse_combo(combo), seed=EVAL_SEED + 7, device=device)
            traj, _ = rollout(model, ddpm, ep, seed=0)
            ok = check(traj, ep)["success"].cpu().numpy()
            ax = axes[row, col]
            for i in range(N_SHOW):
                draw_scene(ax, ep, i, combo)
                P = traj[i, :, :2].cpu().numpy()
                ax.plot(P[:, 0], P[:, 1], "-" if ok[i] else ":", color=COLOR[m] if ok[i] else "red", lw=1.5)
            ax.set_xlim(-1.1, 1.1)
            ax.set_ylim(-1.1, 1.1)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(LABEL[m], fontsize=10)
            if col == 0:
                ax.set_ylabel(f"held-out {combo}")
    fig.suptitle("Rollouts on held-out combinations (dotted red = failure)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "rollouts.png"), dpi=120)
    print("wrote", os.path.join(RESULTS, "rollouts.png"))


if __name__ == "__main__":
    main()
