"""Train the interaction term on pair demos on top of frozen single-constraint
experts (the factorized_local_k0 checkpoint of the same seed), then evaluate on
the dev set (old held-out pairs + triple) and the seen training pairs.

  python -m compgen.ms.train_interact --mode pair --seed 0
"""
import argparse
import json
import os
import time

import gymnasium as gym
import torch

from ..models import DDPM
from . import env as E
from .collect import TRAIN_PAIRS
from .interact import FactorizedInteract
from .testset import DEV
from .collect import OUT as DATA_DIR
from .train import ADIM_STEP, H, OBS_DIM, RESULTS, Normalizer, build_dataset, evaluate

OUT = os.path.join(RESULTS, "..", "ms_int")


def build_interact(mode):
    return FactorizedInteract(H * ADIM_STEP, obs_dim=OBS_DIM, nc=E.NC, pdim=E.PDIM, mode=mode)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="pair", choices=["pair", "set"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pairs", nargs="+", default=TRAIN_PAIRS)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--tag", default=None)
    p.add_argument("--expert", default="opt", choices=["opt", "plan"], help="which demonstrations / experts")
    a = p.parse_args()
    plan = a.expert == "plan"
    ck_dir = os.path.join(RESULTS, "..", "ms_plan") if plan else RESULTS
    data_dir = DATA_DIR + "_plan" if plan else DATA_DIR
    out_dir = OUT.replace("ms_int", "ms_plan_int") if plan else OUT
    device = "cuda"
    torch.manual_seed(a.seed)

    ck = torch.load(os.path.join(ck_dir, f"factorized_local_k0_s{a.seed}.pt"), map_location=device)
    norm = Normalizer.from_state(ck["norm"], device)
    model, ema = build_interact(a.mode).to(device), build_interact(a.mode).to(device)
    for m in (model, ema):
        m.experts.load_state_dict(ck["model"])
        m.experts.requires_grad_(False)
    ema.load_state_dict(model.state_dict())

    obs, act, prm, mask = build_dataset(a.pairs, device, data_dir)
    obs_n, act_n = norm.obs(obs), norm.act(act)
    params = model.interaction_parameters()
    n_params = sum(q.numel() for q in params)
    ddpm = DDPM(device=device)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(0, obs.shape[0], (a.batch,), device=device)
        loss = ddpm.loss(model, act_n[idx], obs_n[idx], prm[idx], mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        if step % 5000 == 0:
            print(f"[interact {a.mode} s{a.seed}] step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    ema.eval()
    os.makedirs(out_dir, exist_ok=True)
    tag = a.tag or f"interact_{a.mode}_s{a.seed}"
    torch.save({"model": ema.state_dict(), "norm": norm.state(), "mode": a.mode}, os.path.join(out_dir, tag + ".pt"))

    env = gym.make("ConstrainedCarry-v1", num_envs=128, obs_mode="state_dict",
                   control_mode="pd_joint_pos", sim_backend="gpu")
    res = evaluate(ema, ddpm, norm, env, DEV + a.pairs)
    out = {"model": tag, "mode": a.mode, "seed": a.seed, "pairs": a.pairs, "n_params_trained": n_params,
           "train_time_s": time.time() - t0, "results": res}
    json.dump(out, open(os.path.join(out_dir, tag + ".json"), "w"), indent=1)
    mean = lambda cs: sum(res[c]["success"] for c in cs) / len(cs)
    print(f"DONE {tag} dev_pairs={mean(DEV[:4]):.3f} dev_triple={res[DEV[4]]['success']:.3f} "
          f"seen_pairs={mean(a.pairs):.3f}", flush=True)


if __name__ == "__main__":
    main()
