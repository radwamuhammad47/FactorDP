"""Evaluate trained WorkcellAssembly policies on the frozen test set
(data/rs/testset.json: 42 combinations of three or more rules, 20 expert-feasible
scenes each). Episodes get T_TEST steps (the longest expert demonstration on the
test set is ~460 steps; the dev evaluation uses 420).

  MUJOCO_GL=egl python -m compgen.rs.test_eval results/rs/dp_unet_k9_s0.pt --workers 8
"""
import argparse
import json
import os

import numpy as np
import torch

from ..models import DDPM
from .policy import build_model
from .train import ADIM_STEP, DATA, H, RESULTS, Normalizer, VecEval, summarize

T_TEST = 600
OUT = os.path.join(RESULTS, "test")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpts", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    test = json.load(open(os.path.join(DATA, "testset.json")))
    eps = [(c, s) for c in sorted(test, key=lambda c: (len(c), c)) for s in test[c]["seeds"]]
    os.makedirs(OUT, exist_ok=True)
    device = "cuda"
    ddpm = DDPM(device=device)
    vec = VecEval(a.workers)
    for path in a.ckpts:
        tag = os.path.basename(path)[:-3]
        out_path = os.path.join(OUT, tag + ".json")
        if os.path.exists(out_path):
            print(f"skip {tag}: exists", flush=True)
            continue
        ck = torch.load(path, map_location=device)
        norm = Normalizer.from_state(ck["norm"], device)
        model = build_model(ck["arch"], H * ADIM_STEP, H).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        res = vec.run(model, ddpm, norm, eps, device, t_max=T_TEST)
        per = {}
        for (c, s), r in zip(eps, res):
            per.setdefault(c, []).append(r)
        out = {c: summarize(rs) for c, rs in per.items()}
        by_k = {k: float(np.mean([out[c]["success"] for c in out if len(c) == k])) for k in (3, 4, 5, 6)}
        json.dump({"ckpt": tag, "t_max": T_TEST, "by_size": by_k, "results": out}, open(out_path, "w"), indent=1)
        print(f"TEST {tag} " + " ".join(f"k{k}={v:.3f}" for k, v in by_k.items()), flush=True)
    vec.close()


if __name__ == "__main__":
    main()
