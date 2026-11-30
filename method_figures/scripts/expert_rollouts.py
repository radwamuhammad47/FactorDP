"""Closed-loop rollouts of a trained FactorDP in one scene that contains two constraints (default: post O and
duct L), with the constraint mask overridden so that only some experts are summed: base only, base + O,
base + L, base + O + L. The scene (fixtures present) is identical in every condition; only which experts
contribute to the noise prediction changes. CPU only.

  CUDA_VISIBLE_DEVICES= MUJOCO_GL=glfw .venv_rs/bin/python method_figures/scripts/expert_rollouts.py \
      --screen 12            # find scenes where the full composition succeeds
  CUDA_VISIBLE_DEVICES= MUJOCO_GL=glfw .venv_rs/bin/python method_figures/scripts/expert_rollouts.py \
      --scene 7000003 --samples 5
"""
import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # one thread per simulator process
    os.environ[_v] = "1"
os.environ["MUJOCO_GL"] = "glfw"           # no rendering context is created: physics only

import numpy as np
import torch

from compgen.models import DDPM
from compgen.rs.obs import SLICE
from compgen.rs.policy import build_model
from compgen.rs.rules import SHORT
from compgen.rs.train import ADIM_STEP, EXEC, H, T_MAX, Normalizer, VecEval, model_inputs

OUT = os.path.join(ROOT, "method_figures", "data")


def load(path):
    ck = torch.load(path, map_location="cpu")
    norm = Normalizer.from_state(ck["norm"], "cpu")
    model = build_model(ck["arch"], H * ADIM_STEP, H)
    model.load_state_dict(ck["model"])
    return model.eval(), norm


@torch.no_grad()
def rollout(vec, model, norm, ddpm, episodes, masks, gen_seed):
    """episodes[i] = (combo, scene seed); masks[i] = experts to sum (string of rule letters).
    Returns per episode the tool and nut positions after every chunk and env.evaluate()."""
    gen = torch.Generator().manual_seed(gen_seed)
    n = len(vec.conns)
    out = []
    for b0 in range(0, len(episodes), n):
        batch, bm = episodes[b0:b0 + n], masks[b0:b0 + n]
        conns = vec.conns[:len(batch)]
        for c, ep in zip(conns, batch):
            c.send(("reset", ep))
        obs = np.stack([c.recv() for c in conns])
        scene = obs.copy()
        mvec = torch.tensor([[float(r in m) for r in SHORT] for m in bm])
        tool, nut = [obs[:, SLICE["tool_p"]].copy()], [obs[:, SLICE["nut_p"]].copy()]
        for _ in range(0, T_MAX, EXEC):
            o = torch.tensor(obs)
            o[:, SLICE["mask"]] = mvec                    # which experts are summed
            a = ddpm.sample(model, *model_inputs(norm, o), H * ADIM_STEP, gen=gen)
            a = norm.unact(a)[:, :EXEC].numpy()
            a[..., 9] = np.where(a[..., 9] > 0, 1.0, -1.0)
            for c, ai in zip(conns, a):
                c.send(("step", ai))
            obs = np.stack([c.recv() for c in conns])
            tool.append(obs[:, SLICE["tool_p"]].copy())
            nut.append(obs[:, SLICE["nut_p"]].copy())
        tool, nut = np.stack(tool, 1), np.stack(nut, 1)
        for i, c in enumerate(conns):
            c.send(("eval", None))
            ev = {k: (list(map(str, v)) if isinstance(v, (tuple, list)) else v if isinstance(v, (bool, str, type(None))) else float(v)) for k, v in c.recv().items()}
            s = scene[i]
            out.append({"combo": batch[i][0], "scene": batch[i][1], "mask": bm[i], "eval": ev,
                        "tool": tool[i].tolist(), "nut": nut[i].tolist(),
                        "peg_p": s[SLICE["peg_p"]].tolist(), "post": s[SLICE["post"]].tolist(),
                        "duct": s[SLICE["duct"]].tolist(), "gap": s[SLICE["gap"]].tolist()})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(ROOT, "results", "rs", "factorized_unet_k0_s0.pt"))
    p.add_argument("--combo", default="OL")
    p.add_argument("--screen", type=int, default=0, help="number of scenes to screen with the full mask")
    p.add_argument("--scene", type=int, default=None)
    p.add_argument("--samples", type=int, default=5, help="sampling seeds per mask condition")
    p.add_argument("--stats", type=int, default=0, help="number of scenes for the outcome statistics")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    model, norm = load(a.ckpt)
    ddpm = DDPM(device="cpu")
    vec = VecEval(a.workers)
    if a.screen:
        seeds = [7_000_000 + i for i in range(a.screen)]
        res = rollout(vec, model, norm, ddpm, [(a.combo, s) for s in seeds], [a.combo] * len(seeds), 0)
        for r in res:
            print(r["scene"], "success", r["eval"]["success"], "contact", r["eval"]["max_path_force"], flush=True)
        json.dump(res, open(os.path.join(OUT, f"screen_{a.combo}.json"), "w"))
    if a.scene is not None:
        conds = ["", a.combo[0], a.combo[1], a.combo]
        eps, masks = [], []
        for m in conds:
            eps += [(a.combo, a.scene)] * a.samples
            masks += [m] * a.samples
        res = []
        for g in range(1):
            res += rollout(vec, model, norm, ddpm, eps, masks, 1)
        for r in res:
            print(repr(r["mask"]), "success", r["eval"]["success"], "seated", r["eval"]["seated"],
                  "contact", round(r["eval"]["max_path_force"], 2), r["eval"].get("worst_pair"), flush=True)
        json.dump(res, open(os.path.join(OUT, f"rollouts_{a.combo}_{a.scene}.json"), "w"))
    if a.stats:
        # every mask condition in each of the first `stats` dev scenes, `samples` sampling seeds each
        conds = ["", a.combo[0], a.combo[1], a.combo]
        eps = [(a.combo, 7_000_000 + i) for i in range(a.stats) for m in conds for _ in range(a.samples)]
        masks = [m for i in range(a.stats) for m in conds for _ in range(a.samples)]
        res = rollout(vec, model, norm, ddpm, eps, masks, 2)
        for r in res:                                   # keep only the outcome, not the paths
            r.pop("tool"), r.pop("nut")
        json.dump(res, open(os.path.join(OUT, f"stats_{a.combo}.json"), "w"))
        print("stats done", len(res), flush=True)
    vec.close()


if __name__ == "__main__":
    main()
