"""Fig. 7 data + plot: where in the motion each expert acts. The trained FactorDP (k0 seed 0) runs closed loop on
post + duct (O+L) development scenes with both experts summed. At every replanning step the chunk is also
sampled without eps_O and without eps_L from the *same* initial noise (DDIM is deterministic given it), and
the influence of an expert is the mean distance (cm) between the planned tool positions with and without it.
CPU only.
  .venv_rs/bin/python method_figures/scripts/expert_influence.py [--run] [--scenes 24]
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["MUJOCO_GL"] = "glfw"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import torch

DATA = os.path.join(ROOT, "method_figures", "data")


@torch.no_grad()
def ddim(model, ddpm, inputs, x, n_steps=10):
    ts = torch.linspace(ddpm.steps - 1, 0, n_steps).long()
    for k, t in enumerate(ts):
        ab = ddpm.abar[t]
        eps = model(x, t.expand(x.shape[0]), *inputs)
        x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-4, 4)
        ab_prev = ddpm.abar[ts[k + 1]] if k + 1 < len(ts) else torch.tensor(1.0)
        x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
    return x


@torch.no_grad()
def run(n_scenes, workers):
    from compgen.models import DDPM
    from compgen.rs.obs import SLICE
    from compgen.rs.rules import SHORT
    from compgen.rs.train import ADIM_STEP, EXEC, H, T_MAX, VecEval, model_inputs
    sys.path.insert(0, os.path.dirname(__file__))
    from expert_rollouts import load
    torch.set_num_threads(4)
    model, norm = load(os.path.join(ROOT, "results", "rs", "factorized_unet_k0_s0.pt"))
    ddpm = DDPM(device="cpu")
    vec = VecEval(workers)
    mvec = lambda m, n: torch.tensor([[float(r in m) for r in SHORT]] * n)
    eps_list = [("OL", 7_000_000 + i) for i in range(n_scenes)]
    out = []
    gen = torch.Generator().manual_seed(3)
    for b0 in range(0, len(eps_list), workers):
        batch = eps_list[b0:b0 + workers]
        conns = vec.conns[:len(batch)]
        for c, ep in zip(conns, batch):
            c.send(("reset", ep))
        obs = np.stack([c.recv() for c in conns])
        scene = obs.copy()
        n = len(batch)
        rec = {"tool": [], "infl_O": [], "infl_L": []}
        for _ in range(0, T_MAX, EXEC):
            o = torch.tensor(obs)
            x_init = torch.randn(n, H * ADIM_STEP, generator=gen)
            plans, full = {}, None
            for m in ("OL", "L", "O"):
                a = ddim(model, ddpm, model_inputs(norm, _with_mask(o, SLICE, mvec(m, n))), x_init.clone())
                plans[m] = norm.unact(a)[:, :, :3].numpy() * 100          # planned tool positions, cm
                if m == "OL":
                    full = norm.unact(a)
            rec["tool"].append(obs[:, SLICE["tool_p"]].copy())
            rec["infl_O"].append(np.linalg.norm(plans["OL"] - plans["L"], axis=-1).mean(1))
            rec["infl_L"].append(np.linalg.norm(plans["OL"] - plans["O"], axis=-1).mean(1))
            act = full[:, :EXEC].numpy()                                     # execute the full composition
            act[..., 9] = np.where(act[..., 9] > 0, 1.0, -1.0)
            for c, ai in zip(conns, act):
                c.send(("step", ai))
            obs = np.stack([c.recv() for c in conns])
        for i, c in enumerate(conns):
            c.send(("eval", None))
            ev = c.recv()
            s = scene[i]
            out.append({"scene": batch[i][1], "success": bool(ev["success"]),
                        "tool": np.stack(rec["tool"], 1)[i].tolist(),
                        "infl_O": np.stack(rec["infl_O"], 1)[i].tolist(),
                        "infl_L": np.stack(rec["infl_L"], 1)[i].tolist(),
                        "post": s[SLICE["post"]].tolist(), "duct": s[SLICE["duct"]].tolist(),
                        "nut": s[SLICE["nut_p"]].tolist(), "peg": s[SLICE["peg_p"]].tolist()})
        print("batch", b0, "done", flush=True)
    vec.close()
    json.dump(out, open(os.path.join(DATA, "influence_OL.json"), "w"))


def _with_mask(o, SLICE, m):
    o = o.clone()
    o[:, SLICE["mask"]] = m
    return o


def plot():
    from figstyle import COL, GRID, INK, MUTED, save, setup
    import matplotlib.pyplot as plt
    setup()
    eps = json.load(open(os.path.join(DATA, "influence_OL.json")))
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.85), gridspec_kw=dict(width_ratios=[1.35, 1, 1], wspace=0.3))
    # (a) one successful episode over time
    ex = next(e for e in eps if e["success"] and e["scene"] == 7000004) if any(
        e["success"] and e["scene"] == 7000004 for e in eps) else next(e for e in eps if e["success"])
    t = np.arange(len(ex["infl_O"])) * 8 / 20.0
    tool = np.array(ex["tool"])
    ax = axes[0]
    ax.plot(t, ex["infl_O"], color=COL["O"], lw=1.4, label=r"$\epsilon_{\rm O}$ (post)")
    ax.plot(t, ex["infl_L"], color=COL["L"], lw=1.4, label=r"$\epsilon_{\rm L}$ (duct)")
    # mark when the tool passes the post and the duct (along the cell, y)
    for key, col in (("post", COL["O"]), ("duct", COL["L"])):
        yf = ex[key][1] if key == "post" else ex[key][0]
        i = int(np.argmin(np.abs(tool[:, 1] - yf) + 10 * (np.arange(len(tool)) < 3)))
        ax.axvline(t[i], color=col, lw=0.7, ls=(0, (2, 2)))
    ax.set_xlabel("time (s)")
    ax.set_ylabel("plan shift without the expert (cm)")
    ax.set_title(f"(a) one rollout (scene {ex['scene']}, success)", loc="left")
    ax.legend(loc="upper right")
    ax.text(0.02, 0.97, "dashed: tool passes the fixture", transform=ax.transAxes, fontsize=5.5, color=MUTED, va="top")
    ax.grid(axis="y", color=GRID, lw=0.5)
    # (b, c) influence against the tool's distance (along the cell) to each fixture, all episodes
    bins = np.linspace(-30, 30, 25)
    for ax, ref, title in ((axes[1], "post", "(b) relative to the post"), (axes[2], "duct", "(c) relative to the duct")):
        for key, col, ls, lab in (("infl_O", COL["O"], "-", r"$\epsilon_{\rm O}$"), ("infl_L", COL["L"], "-", r"$\epsilon_{\rm L}$")):
            d, v = [], []
            for e in eps:
                tl = np.array(e["tool"])
                yf = e[ref][1] if ref == "post" else e[ref][0]
                d.append((tl[:, 1] - yf) * 100)            # > 0: fixture still ahead of the tool (path runs to -y)
                v.append(np.array(e[key]))
            d, v = np.concatenate(d), np.concatenate(v)
            idx = np.digitize(d, bins)
            c = 0.5 * (bins[1:] + bins[:-1])
            med = np.array([np.median(v[idx == i]) if (idx == i).sum() > 5 else np.nan for i in range(1, len(bins))])
            q1 = np.array([np.percentile(v[idx == i], 25) if (idx == i).sum() > 5 else np.nan for i in range(1, len(bins))])
            q3 = np.array([np.percentile(v[idx == i], 75) if (idx == i).sum() > 5 else np.nan for i in range(1, len(bins))])
            ax.plot(c, med, color=col, lw=1.4, ls=ls, label=lab)
            ax.fill_between(c, q1, q3, color=col, alpha=0.15, lw=0)
        ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (2, 2)))
        ax.set_xlabel(f"{ref} ahead of the tool (cm)")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.legend(loc="upper right")
    n_ok = sum(e["success"] for e in eps)
    axes[1].text(0.02, 0.97, f"{len(eps)} rollouts\nmedian, IQR", transform=axes[1].transAxes, fontsize=5.5,
                 color=MUTED, va="top")
    save(fig, "fig7_expert_influence")
    print("episodes", len(eps), "successes", n_ok)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    p.add_argument("--scenes", type=int, default=24)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    if a.run:
        run(a.scenes, a.workers)
    plot()
