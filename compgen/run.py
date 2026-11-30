"""Generate expert data, train one policy, evaluate it on seen and held-out
constraint combinations.

  python -m compgen.run gen
  python -m compgen.run train --model factorized --k 6 --seed 0
"""
import argparse
import json
import os
import random
import time

import torch

from .env import (NC, T, check, combo_name, expert_solve, parse_combo, sample_episodes)
from .models import DDPM, MODELS

H = 8            # action chunk length
EXEC = 4         # actions executed per chunk
ADIM = H * 3
A_SCALE = torch.tensor([20.0, 20.0, 10.0])
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "demos.pt")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")

SINGLES = ["O", "G", "A", "R", "S"]
HELDOUT = ["OG", "OA", "AS", "GR"]           # never in training
POOL = ["OR", "OS", "GA", "GS", "AR", "RS"]  # training pairs, k of these used
EXTRA_TEST = ["OGA"]                          # held-out triple
N_DEMO = 1000
N_EVAL = 300
EVAL_SEED = 12345


def gen_data():
    data = {}
    combos = ["-"] + SINGLES + POOL
    for i, name in enumerate(combos):
        ep = sample_episodes(int(N_DEMO * 1.15), parse_combo(name), seed=1000 + i)
        traj = expert_solve(ep, seed=i)
        ok = check(traj, ep)["success"]
        keep = ok.nonzero(as_tuple=True)[0][:N_DEMO]
        data[name] = {k: v[keep].cpu() for k, v in ep.items()} | {"traj": traj[keep].cpu()}
        print(f"{name:3s} expert success {ok.float().mean():.3f}, kept {len(keep)}")
    os.makedirs(os.path.dirname(DATA), exist_ok=True)
    torch.save(data, DATA)


def make_obs(x, t, g):
    tt = torch.full_like(x[:, :1], t / T)
    return torch.cat([x, tt, g], -1)


def build_dataset(data, combos, device):
    obs, act, prm, mask = [], [], [], []
    for name in combos:
        d = data[name]
        tr = d["traj"].to(device)
        n = tr.shape[0]
        delta = (tr[:, 1:] - tr[:, :-1]) * A_SCALE.to(device)          # (n, T, 3)
        delta = torch.cat([delta, torch.zeros(n, H, 3, device=device)], 1)
        for t in range(T):
            obs.append(make_obs(tr[:, t], t, d["g"].to(device)))
            act.append(delta[:, t:t + H].flatten(1))
            prm.append(d["params"].to(device))
            mask.append(d["mask"].to(device))
    return [torch.cat(z) for z in (obs, act, prm, mask)]


@torch.no_grad()
def rollout(model, ddpm, ep, seed):
    gen = torch.Generator(device=ep["x0"].device).manual_seed(seed)
    x = ep["x0"].clone()
    traj = [x]
    chunk_times = []
    scale = A_SCALE.to(x.device)
    for t0 in range(0, T, EXEC):
        torch.cuda.synchronize()
        s = time.perf_counter()
        a = ddpm.sample(model, make_obs(x, t0, ep["g"]), ep["params"], ep["mask"], ADIM, gen=gen)
        torch.cuda.synchronize()
        chunk_times.append(time.perf_counter() - s)
        a = a.view(-1, H, 3) / scale
        for j in range(min(EXEC, T - t0)):
            x = x + a[:, j]
            traj.append(x)
    return torch.stack(traj, 1), sum(chunk_times) / len(chunk_times)


@torch.no_grad()
def latency(model, ddpm, combo, device, reps=30):
    ep = sample_episodes(1, parse_combo(combo), seed=0, device=device)
    obs = make_obs(ep["x0"], 0, ep["g"])
    for _ in range(5):
        ddpm.sample(model, obs, ep["params"], ep["mask"], ADIM)
    torch.cuda.synchronize()
    s = time.perf_counter()
    for _ in range(reps):
        ddpm.sample(model, obs, ep["params"], ep["mask"], ADIM)
    torch.cuda.synchronize()
    return (time.perf_counter() - s) / reps * 1000


def evaluate(model, ddpm, combos, device):
    res = {}
    for name in combos:
        ep = sample_episodes(N_EVAL, parse_combo(name), seed=EVAL_SEED, device=device)
        traj, _ = rollout(model, ddpm, ep, seed=EVAL_SEED)
        r = check(traj, ep)
        res[name] = {k: v.float().mean().item() for k, v in r.items()}
    return res


def train(args):
    device = "cuda"
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    pairs = rng.sample(POOL, args.k)
    train_combos = ["-"] + SINGLES + pairs
    data = torch.load(DATA)
    obs, act, prm, mask = build_dataset(data, train_combos, device)

    model = MODELS[args.model](ADIM).to(device)
    ema = MODELS[args.model](ADIM).to(device)
    ema.load_state_dict(model.state_dict())
    n_params = sum(p.numel() for p in model.parameters())
    ddpm = DDPM(device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.steps, pct_start=0.05)
    t_start = time.time()
    for step in range(args.steps):
        idx = torch.randint(0, obs.shape[0], (args.batch,), device=device)
        loss = ddpm.loss(model, act[idx], obs[idx], prm[idx], mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        if step % 2000 == 0:
            print(f"[{args.model} k={args.k} s={args.seed}] step {step} loss {loss.item():.4f} "
                  f"({time.time() - t_start:.0f}s)", flush=True)
    train_time = time.time() - t_start

    ema.eval()
    eval_combos = SINGLES + POOL + HELDOUT + EXTRA_TEST
    res = evaluate(ema, ddpm, eval_combos, device)
    lat = {c: latency(ema, ddpm, c, device) for c in ["O", "OG", "OGA"]}
    out = {"model": args.model, "k": args.k, "seed": args.seed, "train_pairs": pairs,
           "n_params": n_params, "train_time_s": train_time, "latency_ms_per_chunk": lat,
           "steps": args.steps, "results": res}
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{args.model}_k{args.k}_s{args.seed}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    torch.save(ema.state_dict(), path.replace(".json", ".pt"))
    held = sum(res[c]["success"] for c in HELDOUT) / len(HELDOUT)
    seen = sum(res[c]["success"] for c in pairs) / max(len(pairs), 1) if pairs else float("nan")
    single = sum(res[c]["success"] for c in SINGLES) / len(SINGLES)
    print(f"DONE {args.model} k={args.k} s={args.seed} params={n_params} single={single:.3f} "
          f"seen_pairs={seen:.3f} heldout_pairs={held:.3f} OGA={res['OGA']['success']:.3f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "train"])
    p.add_argument("--model", default="factorized", choices=list(MODELS))
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-4)
    args = p.parse_args()
    gen_data() if args.cmd == "gen" else train(args)
