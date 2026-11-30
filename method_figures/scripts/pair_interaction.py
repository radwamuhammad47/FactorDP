"""H5 measurement: do two experts interfere when their corrections overlap in time AND action direction?

PRE-REGISTERED (written 2026-11-28 before any pair was measured; hypothesis formed from O+L vs O+G only):
  For each pair {i, j}, FactorDP (k0 checkpoints) runs closed loop on the 24 development scenes of that pair
  with both experts summed. At every replanning step the chunk is re-sampled from the same initial noise
  without eps_i and without eps_j; the corrections are D_i = a(ij) - a(j), D_j = a(ij) - a(i), in normalised
  action units (16 steps x 10 dims, flattened). Per episode, the interference is
      I = sum_t |<D_i,t, D_j,t>| / sqrt(sum_t |D_i,t|^2 * sum_t |D_j,t|^2)      in [0, 1]
  (0: the experts never correct in the same direction at the same time). Pair value: mean over episodes and
  checkpoints. Outcome: composition efficiency SR_ij / (SR_i * SR_j) from the 3-seed dev results.
  Primary test: Spearman correlation between I and efficiency over the 10 pairs without the tilted peg
  (I-pairs excluded a priori: the tilted peg fails alone, 6%). Prediction: negative correlation.
  Secondary: the same over all 15 pairs; positions-only variant.

  .venv_rs/bin/python method_figures/scripts/pair_interaction.py --run --ckpts 0 1 2
  .venv_rs/bin/python method_figures/scripts/pair_interaction.py            # analysis only
"""
import argparse
import itertools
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
def run(seeds, workers, n_eps):
    from compgen.models import DDPM
    from compgen.rs.obs import SLICE
    from compgen.rs.rules import SHORT
    from compgen.rs.train import (ADIM_STEP, DEV_PAIRS, DEV_SEED, EXEC, H, SINGLES, T_MAX, TRAIN_PAIRS, VecEval,
                                  model_inputs)
    sys.path.insert(0, os.path.dirname(__file__))
    from expert_influence import _with_mask, ddim
    from expert_rollouts import load
    torch.set_num_threads(4)
    ddpm = DDPM(device="cpu")
    vec = VecEval(workers)
    combos = ["-"] + SINGLES + TRAIN_PAIRS + DEV_PAIRS
    pairs = TRAIN_PAIRS + DEV_PAIRS
    mvec = lambda m, n: torch.tensor([[float(r in m) for r in SHORT]] * n)
    for s in seeds:
        path = os.path.join(DATA, f"pair_interaction_s{s}.json")
        if os.path.exists(path):
            continue
        model, norm = load(os.path.join(ROOT, "results", "rs", f"factorized_unet_k0_s{s}.pt"))
        gen = torch.Generator().manual_seed(11 + s)
        out = []
        for pair in pairs:
            eps = [(pair, DEV_SEED + 1000 * combos.index(pair) + i) for i in range(n_eps)]
            for b0 in range(0, len(eps), workers):
                batch = eps[b0:b0 + workers]
                conns = vec.conns[:len(batch)]
                for c, ep in zip(conns, batch):
                    c.send(("reset", ep))
                obs = np.stack([c.recv() for c in conns])
                n = len(batch)
                rec = {"Di": [], "Dj": [], "Pi": [], "Pj": []}
                for _ in range(0, T_MAX, EXEC):
                    o = torch.tensor(obs)
                    x_init = torch.randn(n, H * ADIM_STEP, generator=gen)
                    plan = {}
                    for m in (pair, pair[1], pair[0]):
                        plan[m] = ddim(model, ddpm, model_inputs(norm, _with_mask(o, SLICE, mvec(m, n))),
                                       x_init.clone())
                    Di, Dj = plan[pair] - plan[pair[1]], plan[pair] - plan[pair[0]]
                    rec["Di"].append(Di.numpy())
                    rec["Dj"].append(Dj.numpy())
                    pos = lambda a: norm.unact(a)[:, :, :3].numpy() * 100
                    rec["Pi"].append(pos(plan[pair]) - pos(plan[pair[1]]))
                    rec["Pj"].append(pos(plan[pair]) - pos(plan[pair[0]]))
                    act = norm.unact(plan[pair])[:, :EXEC].numpy()
                    act[..., 9] = np.where(act[..., 9] > 0, 1.0, -1.0)
                    for c, ai in zip(conns, act):
                        c.send(("step", ai))
                    obs = np.stack([c.recv() for c in conns])
                for i, c in enumerate(conns):
                    c.send(("eval", None))
                    ev = c.recv()
                    st = lambda k: np.stack([r[i] for r in rec[k]]).reshape(len(rec[k]), -1)
                    out.append({"pair": pair, "scene": batch[i][1], "success": bool(ev["success"]),
                                "I": interference(st("Di"), st("Dj")),
                                "I_pos": interference(st("Pi"), st("Pj")),
                                "mag_i": float(np.linalg.norm(st("Di"), axis=1).mean()),
                                "mag_j": float(np.linalg.norm(st("Dj"), axis=1).mean())})
            print(f"seed {s} pair {pair} done  I={np.mean([e['I'] for e in out if e['pair'] == pair]):.3f}",
                  flush=True)
        json.dump(out, open(path, "w"))
    vec.close()


def interference(Di, Dj):
    """Di, Dj: (T, d) corrections per replanning step."""
    num = np.abs((Di * Dj).sum(1)).sum()
    den = np.sqrt((Di ** 2).sum() * (Dj ** 2).sum()) + 1e-12
    return float(num / den)


def analyse():
    from scipy.stats import spearmanr
    sys.path.insert(0, ROOT)
    from compgen.rs.train import DEV_PAIRS, TRAIN_PAIRS
    res = [json.load(open(os.path.join(ROOT, "results", "rs", f"factorized_unet_k0_s{s}.json")))["results"]
           for s in range(3)]
    sr = lambda c: float(np.mean([r[c]["success"] for r in res]))
    rows = []
    for s in range(3):
        p = os.path.join(DATA, f"pair_interaction_s{s}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    if not rows:
        print("no data")
        return
    table = {}
    for pair in TRAIN_PAIRS + DEV_PAIRS:
        e = [r for r in rows if r["pair"] == pair]
        if not e:
            continue
        eff = sr(pair) / max(sr(pair[0]) * sr(pair[1]), 1e-6)
        table[pair] = dict(I=np.mean([r["I"] for r in e]), I_pos=np.mean([r["I_pos"] for r in e]), sr=sr(pair),
                           eff=eff, n=len(e))
    print(f"{'pair':5s} {'I':>6s} {'I_pos':>6s} {'SR':>5s} {'eff':>6s}  n")
    for k, v in sorted(table.items(), key=lambda kv: kv[1]["I"]):
        print(f"{k:5s} {v['I']:6.3f} {v['I_pos']:6.3f} {v['sr']:5.2f} {v['eff']:6.2f}  {v['n']}")
    for name, keys in (("10 pairs w/o I (primary)", [k for k in table if "I" not in k]), ("all pairs", list(table))):
        for m in ("I", "I_pos"):
            if len(keys) > 3:
                rho, pv = spearmanr([table[k][m] for k in keys], [table[k]["eff"] for k in keys])
                print(f"{name:26s} {m:5s} vs efficiency: Spearman rho={rho:+.2f} p={pv:.3f}  (n={len(keys)})")
    json.dump(table, open(os.path.join(DATA, "pair_interaction_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="store_true")
    p.add_argument("--ckpts", type=int, nargs="*", default=[0])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n_eps", type=int, default=24)
    a = p.parse_args()
    if a.run:
        run(a.ckpts, a.workers, a.n_eps)
    analyse()
