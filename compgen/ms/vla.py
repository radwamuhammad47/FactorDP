"""SmolVLA baseline (LeRobot 0.6.1, run in .venv_vla): fine-tune lerobot/smolvla_base
on the rendered two-camera images, a language instruction naming the active
constraints, and a state vector (22-d low-dim observation + masked constraint
parameters + mask). It predicts the same 8-step relative action chunks as the other
policies and is evaluated with the same closed-loop evaluate().

  .venv_vla/bin/python -m compgen.ms.vla --split k0 --seed 0
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from . import env as E
from .collect import OUT as DATA_DIR, T_POLICY, lowdim_obs
from .train import ADIM_STEP, EVAL, H, OBS_DIM, RESULTS, SPLITS, Normalizer, to_delta
from .vla_data import CAMS, N_DEMOS, RGB_DIR, STRIDE, images, instruction

OUT = os.path.join(RESULTS, "..", "ms_vla")
STATE_DIM = OBS_DIM + E.NC * E.PDIM + E.NC
IMG = 128 * 128 * 3
IMG_KEYS = [f"observation.images.{c}" for c in CAMS]


def make_policy(device):
    feats = {OBS_STATE: PolicyFeature(FeatureType.STATE, (STATE_DIM,))}
    feats.update({k: PolicyFeature(FeatureType.VISUAL, (3, 128, 128)) for k in IMG_KEYS})
    cfg = SmolVLAConfig(input_features=feats, output_features={ACTION: PolicyFeature(FeatureType.ACTION, (ADIM_STEP,))},
                        chunk_size=H, n_action_steps=H, max_state_dim=64, device=device)
    policy = SmolVLAPolicy(cfg)
    base = load_file(hf_hub_download("lerobot/smolvla_base", "model.safetensors"))
    own = policy.state_dict()
    keep = {k: v for k, v in base.items() if k in own and own[k].shape == v.shape}
    policy.load_state_dict(keep, strict=False)
    print(f"loaded {len(keep)}/{len(own)} tensors from smolvla_base; new: "
          f"{sorted(k for k in own if k not in keep)[:6]}", flush=True)
    return policy.to(device)


def state_vec(low_n, prm, mask, pm, ps):
    return torch.cat([low_n, ((prm * mask[..., None]).flatten(1) - pm) / ps, mask], -1)


class Tokens:
    def __init__(self, cfg):
        self.tok = AutoTokenizer.from_pretrained(cfg.vlm_model_name)

    def __call__(self, combos, device):
        out = self.tok([instruction(c) + "\n" for c in combos], padding="longest", return_tensors="pt")
        return out["input_ids"].to(device), out["attention_mask"].bool().to(device)


def load_split(combos):
    """Low-dim obs, chunk actions, params, mask, combo index and image coordinates for
    the first N_DEMOS demos at every STRIDE-th step."""
    obs, act, prm, mask, cid, ref = [], [], [], [], [], []
    for ci, c in enumerate(combos):
        d = torch.load(os.path.join(DATA_DIR, f"{c}.pt"))
        n, T = min(N_DEMOS, d["act"].shape[0]), d["act"].shape[1]
        a = torch.cat([d["act"][:n], d["act"][:n, -1:].expand(n, H, ADIM_STEP)], 1)
        pre = torch.cat([d["obs"][:n, :1], d["obs"][:n, :-1]], 1).clone()
        pre[..., -1] = torch.arange(T).float() / T_POLICY
        for k, t in enumerate(range(0, T, STRIDE)):
            obs.append(pre[:, t])
            act.append(to_delta(pre[:, t], a[:, t:t + H]).flatten(1))
            prm.append(d["params"][:n])
            mask.append(d["mask"][:n])
            cid.append(torch.full((n,), ci))
            ref.append(torch.stack([torch.arange(n), torch.full((n,), k)], -1))
    return [torch.cat(z) for z in (obs, act, prm, mask, cid, ref)]


class VLASampler:
    """Stands in for DDPM in train.evaluate: the observation carries the images."""

    def __init__(self, policy, tokens, pm, ps, combo):
        self.policy, self.tokens, self.pm, self.ps, self.combo = policy, tokens, pm, ps, combo

    @torch.no_grad()
    def sample(self, model, obs_n, prm, mask, adim, gen=None):
        B = obs_n.shape[0]
        img = obs_n[:, OBS_DIM:].view(B, 2, 128, 128, 3).permute(0, 1, 4, 2, 3) / 255.0
        tok, att = self.tokens([self.combo] * B, obs_n.device)
        batch = {OBS_STATE: state_vec(obs_n[:, :OBS_DIM], prm, mask, self.pm, self.ps),
                 OBS_LANGUAGE_TOKENS: tok, OBS_LANGUAGE_ATTENTION_MASK: att}
        batch.update({k: img[:, i] for i, k in enumerate(IMG_KEYS)})
        noise = torch.randn(B, H, self.policy.config.max_action_dim, device=obs_n.device, generator=gen)
        self.policy.reset()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = self.policy.predict_action_chunk(batch, noise=noise)
        return a.float().flatten(1)


def rgb_obs_fn(norm):
    if norm.om.shape[0] == OBS_DIM:
        norm.om = torch.cat([norm.om, torch.zeros(2 * IMG, device=norm.om.device)])
        norm.os = torch.cat([norm.os, torch.ones(2 * IMG, device=norm.os.device)])

    def fn(u, t):
        return torch.cat([lowdim_obs(u, t), images(u.get_obs()).flatten(1).float()], -1)
    return fn


def evaluate_vla(policy, tokens, norm, pm, ps, combos, obj_set="train", seeds=None):
    import gymnasium as gym
    from .train import evaluate
    env = gym.make("ConstrainedCarry-v1", num_envs=128, obs_mode="rgb", control_mode="pd_joint_pos",
                   sim_backend="gpu", obj_set=obj_set)
    fn = rgb_obs_fn(norm)
    res = {}
    for i, c in enumerate(combos):
        r = evaluate(policy, VLASampler(policy, tokens, pm, ps, c), norm, env, [c],
                     seeds=[seeds[i] if seeds else default_seed(c)], obs_fn=fn)
        res[c] = r[c]
    env.close()
    return res


def default_seed(c):
    """Same scene seed as train.evaluate over the full EVAL list."""
    from .train import EVAL_SEED
    return EVAL_SEED + 100 * EVAL.index(c)


def load_saved(tag, device="cuda"):
    policy = SmolVLAPolicy.from_pretrained(os.path.join(OUT, tag)).to(device).eval()
    st = torch.load(os.path.join(OUT, tag, "norm.pt"))
    return policy, Tokens(policy.config), st, st["pm"].to(device), st["ps"].to(device)


def run_dev(tag, device="cuda"):
    """Dev/seen evaluation (the EVAL list) of a saved run, in a fresh process."""
    policy, tokens, st, pm, ps = load_saved(tag, device)
    split, seed = tag.split("_")[1], int(tag.split("_s")[-1])
    res = evaluate_vla(policy, tokens, Normalizer.from_state(st["norm"], device), pm, ps, EVAL)
    json.dump({"model": "smolvla", "split": split, "seed": seed, "results": res},
              open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    print(f"DONE {tag}", flush=True)


def run_test(tag, device="cuda"):
    """Frozen test set (same scenes as compgen.ms.test) for a saved SmolVLA run."""
    from .testset import DEV, TEST_COMBOS, TEST_SEED
    from .test import ALL
    path = os.path.join(RESULTS, "..", "ms_test", f"ms_vla__{tag}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    policy, tokens, st, pm, ps = load_saved(tag, device)
    for obj_set, combos in (("train", TEST_COMBOS), ("novel", ALL)):
        todo = [c for c in combos if f"{obj_set}/{c}" not in res]
        if not todo:
            continue
        norm = Normalizer.from_state(st["norm"], device)
        r = evaluate_vla(policy, tokens, norm, pm, ps, todo, obj_set,
                         seeds=[TEST_SEED + 100 * ALL.index(c) for c in todo])
        res.update({f"{obj_set}/{c}": v for c, v in r.items()})
        json.dump(res, open(path, "w"), indent=1)
    t = [res[f"train/{c}"]["success"] for c in TEST_COMBOS]
    print(f"TEST ms_vla/{tag} train_obj={sum(t) / len(t):.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", default=None, help="evaluate a saved run (tag) on the test set and exit")
    p.add_argument("--dev", default=None, help="evaluate a saved run (tag) on the dev/seen list and exit")
    p.add_argument("--split", default="k0", choices=list(SPLITS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--eval", nargs="+", default=EVAL)
    a = p.parse_args()
    if a.test:
        return run_test(a.test)
    if a.dev:
        return run_dev(a.dev)
    device = "cuda"
    torch.manual_seed(a.seed)
    combos = SPLITS[a.split]
    obs, act, prm, mask, cid, ref = load_split(combos)
    obs, act = obs.to(device), act.to(device)
    norm = Normalizer(obs, act)
    flat = (prm * mask[..., None]).flatten(1)
    pm, ps = flat.mean(0).to(device), flat.std(0).clamp(min=1e-3).to(device)
    obs_n, act_n = norm.obs(obs), norm.act(act).view(-1, H, ADIM_STEP)
    prm, mask = prm.to(device), mask.to(device)
    rgb = [np.load(os.path.join(RGB_DIR, f"{c}.npy"), mmap_mode="r") for c in combos]

    policy = make_policy(device)
    tokens = Tokens(policy.config)
    params = [q for q in policy.parameters() if q.requires_grad]
    print(f"trainable {sum(q.numel() for q in params) / 1e6:.1f}M / {sum(q.numel() for q in policy.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=1e-10)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05,
                                                final_div_factor=40)
    policy.train()
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(0, obs.shape[0], (a.batch,))
        imgs = np.stack([rgb[int(cid[i])][int(ref[i, 0]), int(ref[i, 1])] for i in idx])     # (B, 2, H, W, 3)
        img = torch.from_numpy(imgs).to(device).permute(0, 1, 4, 2, 3).float() / 255.0
        tok, att = tokens([combos[int(cid[i])] for i in idx], device)
        g = idx.to(device)
        batch = {OBS_STATE: state_vec(obs_n[g], prm[g], mask[g], pm, ps), ACTION: act_n[g],
                 OBS_LANGUAGE_TOKENS: tok, OBS_LANGUAGE_ATTENTION_MASK: att}
        batch.update({k: img[:, i] for i, k in enumerate(IMG_KEYS)})
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy.forward(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f"[smolvla {a.split} s{a.seed}] step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    train_time = time.time() - t0
    policy.eval()
    os.makedirs(OUT, exist_ok=True)
    tag = f"smolvla_{a.split}_s{a.seed}"
    policy.save_pretrained(os.path.join(OUT, tag))
    torch.save({"norm": norm.state(), "pm": pm.cpu(), "ps": ps.cpu()}, os.path.join(OUT, tag, "norm.pt"))
    del opt, params, obs_n, act_n                     # release training memory before building the sim
    torch.cuda.empty_cache()
    res = evaluate_vla(policy, tokens, norm, pm, ps, a.eval)
    json.dump({"model": "smolvla", "split": a.split, "seed": a.seed, "train_time_s": train_time, "results": res},
              open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    print(f"DONE {tag}", flush=True)


if __name__ == "__main__":
    main()
