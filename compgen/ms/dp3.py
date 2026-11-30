"""DP3 baseline (3D Diffusion Policy, Ze et al. 2024): a light per-point MLP with
max-pooling encodes a 512-point cloud into a 64-d feature, which is concatenated
with the low-dim state and fed with the constraint parameters to the same
conditional UNet as the Diffusion Policy baseline.

  python -m compgen.ms.dp3 --split k0 --seed 0
"""
import argparse
import json
import os
import time

import gymnasium as gym
import torch
import torch.nn as nn

from ..models import DDPM
from . import env as E
from .collect import lowdim_obs
from .pcd import N_PTS, PCD_DIR, cloud
from .train import (ADIM_STEP, EVAL, H, OBS_DIM, RESULTS, SPLITS, Normalizer, build_dataset, evaluate)
from .unet import DPUNet

PCD_FEAT = 64
OUT = os.path.join(RESULTS, "..", "ms_dp3")


class DP3(nn.Module):
    def __init__(self, adim, obs_dim=OBS_DIM, nc=E.NC, pdim=E.PDIM):
        super().__init__()
        self.low = obs_dim
        layers, d = [], 3
        for w in (64, 128, 256):
            layers += [nn.Linear(d, w), nn.LayerNorm(w), nn.ReLU()]
            d = w
        self.point_mlp = nn.Sequential(*layers)
        self.proj = nn.Sequential(nn.Linear(256, PCD_FEAT), nn.LayerNorm(PCD_FEAT))
        self.unet = DPUNet(adim, H, obs_dim + PCD_FEAT, nc, pdim)

    def forward(self, a, t, obs, prm, mask):
        pts = obs[:, self.low:].reshape(obs.shape[0], N_PTS, 3)
        f = self.proj(self.point_mlp(pts).max(1).values)
        return self.unet(a, t, torch.cat([obs[:, :self.low], f], -1), prm, mask)


def build_pcd(combos):
    """Clouds aligned with build_dataset's (combo, t, demo) order and its one-step
    observation shift. Kept on the CPU in float16."""
    out = []
    for c in combos:
        pc = torch.load(os.path.join(PCD_DIR, f"{c}.pt"))           # (n, T, P, 3)
        pre = torch.cat([pc[:, :1], pc[:, :-1]], 1)
        out += [pre[:, t].flatten(1) for t in range(pc.shape[1])]
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="k0", choices=list(SPLITS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--eval", nargs="+", default=EVAL)
    a = p.parse_args()
    device = "cuda"
    torch.manual_seed(a.seed)
    obs, act, prm, mask = build_dataset(SPLITS[a.split], device)
    pcd = build_pcd(SPLITS[a.split]).to(device)                       # float16 on the GPU
    norm = Normalizer(obs, act)
    obs_n, act_n = norm.obs(obs), norm.act(act)
    model, ema = DP3(H * ADIM_STEP).to(device), DP3(H * ADIM_STEP).to(device)
    ema.load_state_dict(model.state_dict())
    n_params = sum(q.numel() for q in model.parameters())
    ddpm = DDPM(device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(0, obs.shape[0], (a.batch,), device=device)
        o = torch.cat([obs_n[idx], pcd[idx].float()], -1)
        loss = ddpm.loss(model, act_n[idx], o, prm[idx], mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        if step % 5000 == 0:
            print(f"[dp3 {a.split} s{a.seed}] step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    train_time = time.time() - t0
    del pcd, obs, act
    ema.eval()
    os.makedirs(OUT, exist_ok=True)
    tag = f"dp3_{a.split}_s{a.seed}"
    torch.save({"model": ema.state_dict(), "norm": norm.state(), "arch": "dp3"}, os.path.join(OUT, tag + ".pt"))
    env = gym.make("ConstrainedCarry-v1", num_envs=128, obs_mode="pointcloud", control_mode="pd_joint_pos",
                   sim_backend="gpu")
    res = evaluate(ema, ddpm, norm, env, a.eval, obs_fn=pcd_obs_fn(norm))
    json.dump({"model": "dp3", "split": a.split, "seed": a.seed, "n_params": n_params, "train_time_s": train_time,
               "results": res}, open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    print(f"DONE {tag}", flush=True)


def pcd_obs_fn(norm):
    """evaluate() normalises the whole observation, so append the cloud with an
    identity normalisation for its dimensions."""
    if norm.om.shape[0] == OBS_DIM:
        pad = N_PTS * 3
        norm.om = torch.cat([norm.om, torch.zeros(pad, device=norm.om.device)])
        norm.os = torch.cat([norm.os, torch.ones(pad, device=norm.os.device)])
    gen = torch.Generator(device="cuda").manual_seed(0)

    def fn(u, t):
        return torch.cat([lowdim_obs(u, t), cloud(u.get_obs(), gen).flatten(1)], -1)
    return fn


if __name__ == "__main__":
    main()
