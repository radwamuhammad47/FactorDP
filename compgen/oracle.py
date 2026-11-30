"""Control: train with the held-out pairs included (in-distribution ceiling for
those exact combinations). Also re-measures inference latency in isolation.

  python -m compgen.oracle gen
  python -m compgen.oracle train --model mono_tf --seed 0
  python -m compgen.oracle latency
"""
import argparse
import glob
import json
import os
import time

import torch

from .env import check, expert_solve, parse_combo, sample_episodes
from .models import DDPM, MODELS
from .run import (ADIM, DATA, HELDOUT, N_DEMO, POOL, RESULTS, SINGLES, EXTRA_TEST,
                  build_dataset, evaluate, latency)

DATA_HELD = DATA.replace("demos.pt", "demos_heldout.pt")


def gen():
    data = {}
    for i, name in enumerate(HELDOUT):
        ep = sample_episodes(int(N_DEMO * 1.15), parse_combo(name), seed=5000 + i)
        traj = expert_solve(ep, seed=50 + i)
        ok = check(traj, ep)["success"]
        keep = ok.nonzero(as_tuple=True)[0][:N_DEMO]
        data[name] = {k: v[keep].cpu() for k, v in ep.items()} | {"traj": traj[keep].cpu()}
        print(f"{name} expert success {ok.float().mean():.3f}, kept {len(keep)}")
    torch.save(data, DATA_HELD)


def train(args):
    device = "cuda"
    torch.manual_seed(args.seed)
    data = torch.load(DATA) | torch.load(DATA_HELD)
    obs, act, prm, mask = build_dataset(data, ["-"] + SINGLES + POOL + HELDOUT, device)
    model = MODELS[args.model](ADIM).to(device)
    ema = MODELS[args.model](ADIM).to(device)
    ema.load_state_dict(model.state_dict())
    ddpm = DDPM(device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=args.steps, pct_start=0.05)
    for step in range(args.steps):
        idx = torch.randint(0, obs.shape[0], (1024,), device=device)
        loss = ddpm.loss(model, act[idx], obs[idx], prm[idx], mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
    ema.eval()
    res = evaluate(ema, ddpm, HELDOUT + EXTRA_TEST, device)
    with open(os.path.join(RESULTS, f"oracle_{args.model}_s{args.seed}.json"), "w") as f:
        json.dump({"model": args.model, "seed": args.seed, "results": res}, f, indent=1)
    held = sum(res[c]["success"] for c in HELDOUT) / len(HELDOUT)
    print(f"ORACLE {args.model} s={args.seed} heldout_pairs(in-dist)={held:.3f} OGA={res['OGA']['success']:.3f}", flush=True)


def measure_latency():
    """Batch-1 latency per action chunk (10 DDIM steps), GPU otherwise idle."""
    ddpm = DDPM()
    out = {}
    for m in MODELS:
        model = MODELS[m](ADIM).cuda().eval()
        model.load_state_dict(torch.load(os.path.join(RESULTS, f"{m}_k6_s0.pt")))
        out[m] = {c: latency(model, ddpm, c, "cuda", reps=100) for c in ["-", "O", "OG", "OGA", "OGAS"]}
        print(m, {c: f"{v:.1f}ms" for c, v in out[m].items()})
    with open(os.path.join(RESULTS, "latency.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "train", "latency"])
    p.add_argument("--model", default="mono_tf")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=40000)
    a = p.parse_args()
    {"gen": gen, "train": lambda: train(a), "latency": measure_latency}[a.cmd]()
