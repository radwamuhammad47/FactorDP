"""Train a diffusion policy on ConstrainedCarry demos and evaluate it closed-loop
in ManiSkill on seen and held-out constraint combinations.

  python -m compgen.ms.train --model factorized --split k0 --seed 0
"""
import argparse
import json
import math
import os
import time

import gymnasium as gym
import torch

from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix

from ..models import DDPM, MODELS
from . import env as E
from .collect import (HELDOUT_PAIRS, HELDOUT_TRIPLE, OUT as DATA_DIR, SINGLES, T_POLICY, TRAIN_PAIRS,
                      lowdim_obs)
from .expert import CLOSE, OPEN, get_ik, pose_action, scripted_pick, wrap_half_pi
from .local import FactorizedLocal, MonoLocalMLP, MonoLocalTransformer
from .unet import DPUNet

H, EXEC = 8, 4
ADIM_STEP = 7
OBS_DIM = 22
RESULTS = os.path.join(os.path.dirname(__file__), "..", "..", "results", "ms")
SPLITS = {"k0": ["-"] + SINGLES, "k9": ["-"] + SINGLES + TRAIN_PAIRS}
EVAL = ["-"] + SINGLES + TRAIN_PAIRS + HELDOUT_PAIRS + HELDOUT_TRIPLE
EVAL_SEED = 777
SLACK = 10


def build_model(name):
    kw = dict(obs_dim=OBS_DIM, nc=E.NC, pdim=E.PDIM)
    if name == "dp_unet":
        return DPUNet(H * ADIM_STEP, H, **kw)
    if name == "factorized_local":
        return FactorizedLocal(H * ADIM_STEP, **kw)
    if name == "factorized_local_unscoped":
        return FactorizedLocal(H * ADIM_STEP, scoped=False, **kw)
    if name == "mono_local_tf":
        return MonoLocalTransformer(H * ADIM_STEP, **kw)
    if name == "mono_local_mlp":
        return MonoLocalMLP(H * ADIM_STEP, **kw)
    return MODELS[name](H * ADIM_STEP, **kw)


def to_delta(obs, act):
    """Absolute TCP targets -> chunk actions: xy and yaw relative to the TCP at the
    chunk start, height and tilt absolute. obs (N, 22); act (N, H, 7) -> (N, H, 7)."""
    yaw_now = torch.atan2(obs[:, 4], obs[:, 3]) / 2          # mod pi
    d = act.clone()
    d[..., :2] = act[..., :2] - obs[:, None, :2]
    d[..., 3] = wrap_half_pi(act[..., 3] - yaw_now[:, None])
    return d


def build_dataset(combos, device, data_dir=DATA_DIR):
    obs, act, prm, mask = [], [], [], []
    for c in combos:
        d = torch.load(os.path.join(data_dir, f"{c}.pt"))
        n, T = d["act"].shape[:2]
        a = torch.cat([d["act"], d["act"][:, -1:].expand(n, H, ADIM_STEP)], 1)   # hold last action
        # the recorder stores obs *after* executing act[t]; the policy needs the obs before it,
        # i.e. the stored obs of step t-1 (step 0 reuses its own, one ~5 mm step later)
        pre = torch.cat([d["obs"][:, :1], d["obs"][:, :-1]], 1).clone()
        pre[..., -1] = torch.arange(T).float() / T_POLICY
        for t in range(T):
            o = pre[:, t]
            obs.append(o)
            act.append(to_delta(o, a[:, t:t + H]).flatten(1))
            prm.append(d["params"])
            mask.append(d["mask"])
    out = [torch.cat(z).to(device) for z in (obs, act, prm, mask)]
    return out


class Normalizer:
    def __init__(self, obs, act):
        self.om, self.os = obs.mean(0), obs.std(0).clamp(min=1e-3)
        a = act.view(act.shape[0], H, ADIM_STEP)
        self.am, self.as_ = a.mean((0, 1)), a.std((0, 1)).clamp(min=1e-3)

    def obs(self, o):
        return (o - self.om) / self.os

    def act(self, a):
        return ((a.view(-1, H, ADIM_STEP) - self.am) / self.as_).flatten(1)

    def unact(self, a):
        return a.view(-1, H, ADIM_STEP) * self.as_ + self.am

    def state(self):
        return {k: v.cpu() for k, v in vars(self).items()}

    @classmethod
    def from_state(cls, st, device):
        n = cls.__new__(cls)
        for k, v in st.items():
            setattr(n, k, v.to(device))
        return n


@torch.no_grad()
def evaluate(model, ddpm, norm, env, combos, n_resets=1, seeds=None, obs_fn=lowdim_obs):
    """seeds: per-combo scene seed (default EVAL_SEED + 100 * index); obs_fn(u, t)
    builds the policy observation (DP3 appends a point cloud)."""
    u = env.unwrapped
    res = {}
    for ci, combo in enumerate(combos):
        agg = {}
        for r in range(n_resets):
            env.reset(seed=(seeds[ci] if seeds else EVAL_SEED + 100 * ci) + r, options={"combo": "" if combo == "-" else combo})
            scripted_pick(env)
            u.activate_fixtures()
            gen = torch.Generator(device=u.device).manual_seed(r)
            info = None
            for t0 in range(0, T_POLICY + SLACK, EXEC):
                o = obs_fn(u, min(t0, T_POLICY))
                a = ddpm.sample(model, norm.obs(o), u.cparams, u.cmask, H * ADIM_STEP, gen=gen)
                a = norm.unact(a)
                R = quaternion_to_matrix(u.agent.tcp.pose.q)
                yaw_full = torch.atan2(R[:, 1, 0], R[:, 0, 0])
                p0 = u.agent.tcp.pose.p.clone()
                for j in range(EXEC):
                    grip = torch.where(a[:, j, 6] > 0, OPEN, CLOSE)
                    target = torch.cat([p0[:, :2] + a[:, j, :2], a[:, j, 2:3]], -1)
                    _, _, _, _, info = env.step(pose_action(env, target, yaw_full + a[:, j, 3], a[:, j, 4:6], grip))
            for k, v in info.items():
                if k.startswith("pass_") or k in ("success",):
                    agg.setdefault(k, []).append(v.float().mean().item())
        res[combo] = {k: sum(v) / len(v) for k, v in agg.items()}
        print(f"  eval {combo:4s} success {res[combo]['success']:.3f}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="factorized", choices=list(MODELS) + ["dp_unet", "factorized_local", "factorized_local_unscoped",
                                                                      "mono_local_tf", "mono_local_mlp"])
    p.add_argument("--split", default="k0", choices=list(SPLITS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--num_envs", type=int, default=128)
    p.add_argument("--eval", nargs="+", default=EVAL)
    p.add_argument("--expert", default="opt", choices=["opt", "plan"], help="which demonstrations to train on")
    a = p.parse_args()
    data_dir, out_dir = (DATA_DIR, RESULTS) if a.expert == "opt" else (DATA_DIR + "_plan", os.path.join(RESULTS, "..", "ms_plan"))
    device = "cuda"
    torch.manual_seed(a.seed)

    obs, act, prm, mask = build_dataset(SPLITS[a.split], device, data_dir)
    norm = Normalizer(obs, act)
    obs_n, act_n = norm.obs(obs), norm.act(act)
    model, ema = build_model(a.model).to(device), build_model(a.model).to(device)
    if hasattr(model, "set_norm"):
        model.set_norm(norm.om, norm.os)
    ema.load_state_dict(model.state_dict())
    n_params = sum(q.numel() for q in model.parameters())
    ddpm = DDPM(device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(0, obs.shape[0], (a.batch,), device=device)
        loss = ddpm.loss(model, act_n[idx], obs_n[idx], prm[idx], mask[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        if step % 5000 == 0:
            print(f"[{a.model} {a.split} s{a.seed}] step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    train_time = time.time() - t0
    ema.eval()
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{a.model}_{a.split}_s{a.seed}"
    torch.save({"model": ema.state_dict(), "norm": norm.state(), "arch": a.model}, os.path.join(out_dir, tag + ".pt"))

    env = gym.make("ConstrainedCarry-v1", num_envs=a.num_envs, obs_mode="state_dict",
                   control_mode="pd_joint_pos", sim_backend="gpu")
    res = evaluate(ema, ddpm, norm, env, a.eval)
    out = {"model": a.model, "split": a.split, "seed": a.seed, "n_params": n_params,
           "train_time_s": train_time, "results": res}
    with open(os.path.join(out_dir, tag + ".json"), "w") as f:
        json.dump(out, f, indent=1)
    seen = [c for c in TRAIN_PAIRS if c in SPLITS[a.split]]
    mean = lambda cs: sum(res[c]["success"] for c in cs if c in res) / max(sum(c in res for c in cs), 1)
    print(f"DONE {tag} params={n_params} singles={mean(SINGLES):.3f} seen_pairs={mean(seen):.3f} "
          f"heldout_pairs={mean(HELDOUT_PAIRS):.3f} triple={mean(HELDOUT_TRIPLE):.3f}", flush=True)


if __name__ == "__main__":
    main()
