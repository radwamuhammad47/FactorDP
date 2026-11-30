"""Inference-time composition baseline (composable diffusion applied to a single Diffusion Policy). A DP trained
on F_k0 (no constraint + single constraints, conditioned on the constraint mask) is sampled for a set S with
    eps = eps(o_0) + sum_{i in S} [eps(o_i) - eps(o_0)],
where o_i is the observation as it would look with constraint i alone (fixture entries and mask bits of the
other constraints zeroed, as in the single-constraint training data) and o_0 the no-constraint observation.
No training; same DDIM sampler, dev scenes and frozen test set as every other model. CPU only.

  CUDA_VISIBLE_DEVICES= MUJOCO_GL=glfw OMP_NUM_THREADS=1 \
    .venv_rs/bin/python -m compgen.rs.composed_eval results/rs/dp_unet_k0_s0.pt --dev --test --workers 8
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from ..models import DDPM
from .obs import SLICE
from .policy import build_model
from .rules import SHORT
from .train import (ADIM_STEP, DATA, DEV_PAIRS, DEV_SEED, EXEC, H, RESULTS, SINGLES, T_MAX, TRAIN_PAIRS,
                    Normalizer, VecEval, model_inputs, summarize)

OUT = os.path.join(RESULTS, "composed")
FIXTURE = {"O": "post", "L": "duct", "G": "gap", "Y": "key"}      # I and F have no fixture entries
T_TEST = 600


def restrict(o, keep):
    """Raw observations as they would look with only the constraints in `keep` active."""
    o = o.clone()
    for j, r in enumerate(SHORT):
        if r not in keep:
            if r in FIXTURE:
                o[:, SLICE[FIXTURE[r]]] = 0
            o[:, SLICE["mask"].start + j] = 0
    return o


class Composer:
    """Builds, for one replanning step, the stacked conditional inputs and a model function for ddpm.sample."""

    def __init__(self, model, norm):
        self.model, self.norm = model, norm

    def prepare(self, o):
        B = o.shape[0]
        mask = o[:, SLICE["mask"]].bool()
        rows, parts = [torch.arange(B)], [restrict(o, "")]
        self.groups = []                                   # (rule index, sample indices)
        for j, r in enumerate(SHORT):
            idx = mask[:, j].nonzero(as_tuple=True)[0]
            if idx.numel():
                rows.append(idx)
                parts.append(restrict(o[idx], r))
                self.groups.append((j, idx))
        self.rows = torch.cat(rows)
        self.inputs = model_inputs(self.norm, torch.cat(parts))
        self.B = B

    def __call__(self, x, t, *_):
        e = self.model(x[self.rows], t[self.rows], *self.inputs)
        e0 = e[:self.B]
        out = e0.clone()
        k = self.B
        for _, idx in self.groups:
            out.index_add_(0, idx, e[k:k + idx.numel()] - e0[idx])
            k += idx.numel()
        return out


@torch.no_grad()
def run(vec, comp, ddpm, norm, episodes, t_max, gen_seed=0):
    out = [None] * len(episodes)
    n = len(vec.conns)
    gen = torch.Generator().manual_seed(gen_seed)
    for b0 in range(0, len(episodes), n):
        batch = episodes[b0:b0 + n]
        conns = vec.conns[:len(batch)]
        for c, ep in zip(conns, batch):
            c.send(("reset", ep))
        obs = np.stack([c.recv() for c in conns])
        for _ in range(0, t_max, EXEC):
            o = torch.tensor(obs)
            comp.prepare(o)
            a = ddpm.sample(comp, o, None, None, H * ADIM_STEP, gen=gen)
            a = norm.unact(a)[:, :EXEC].numpy()
            a[..., 9] = np.where(a[..., 9] > 0, 1.0, -1.0)
            for c, ai in zip(conns, a):
                c.send(("step", ai))
            obs = np.stack([c.recv() for c in conns])
        for i, c in enumerate(conns):
            c.send(("eval", None))
            out[b0 + i] = c.recv()
        print(f"  {b0 + len(batch)}/{len(episodes)} episodes  {time.strftime('%H:%M')}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--dev", action="store_true", help="the 15 pairs on the development scenes")
    p.add_argument("--test", action="store_true", help="frozen test set, combinations of 3 constraints")
    p.add_argument("--n_eps", type=int, default=24)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    ddpm = DDPM(device="cpu")
    vec = VecEval(a.workers)
    # the dev scenes exactly as in train.py: combos ["-"] + singles + train pairs + dev pairs, 24 episodes each
    combos = ["-"] + SINGLES + TRAIN_PAIRS + DEV_PAIRS
    pairs = TRAIN_PAIRS + DEV_PAIRS
    dev_eps = [(c, DEV_SEED + 1000 * combos.index(c) + i) for c in pairs for i in range(a.n_eps)]
    test = json.load(open(os.path.join(DATA, "testset.json")))
    test_eps = [(c, s) for c in sorted(test) if len(c) == 3 for s in test[c]["seeds"]]
    for path in a.ckpts:
        tag = os.path.basename(path)[:-3]
        ck = torch.load(path, map_location="cpu")
        norm = Normalizer.from_state(ck["norm"], "cpu")
        model = build_model(ck["arch"], H * ADIM_STEP, H)
        model.load_state_dict(ck["model"])
        comp = Composer(model.eval(), norm)
        for kind, eps, t_max, flag in (("dev", dev_eps, T_MAX, a.dev), ("test", test_eps, T_TEST, a.test)):
            out_path = os.path.join(OUT, f"{tag}_{kind}.json")
            if not flag or os.path.exists(out_path):
                continue
            print(f"{tag} {kind}: {len(eps)} episodes", flush=True)
            res = run(vec, comp, ddpm, norm, eps, t_max)
            per = {}
            for (c, _), r in zip(eps, res):
                per.setdefault(c, []).append(r)
            summ = {c: summarize(rs) for c, rs in per.items()}
            mean = float(np.mean([v["success"] for v in summ.values()]))
            json.dump({"ckpt": tag, "kind": kind, "t_max": t_max, "mean_success": mean, "results": summ},
                      open(out_path, "w"), indent=1)
            print(f"COMPOSED {tag} {kind} mean success {mean:.3f}", flush=True)
    vec.close()


if __name__ == "__main__":
    main()
