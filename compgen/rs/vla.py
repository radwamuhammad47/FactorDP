"""SmolVLA baseline for WorkcellAssembly (LeRobot 0.6.1, run in .venv_vla):
fine-tune lerobot/smolvla_base on the overhead and wrist camera images
(compgen.rs.vla_data), a language instruction naming the active rules, and the
same state vector as the other policies (normalised observation with the joint
angles and clock hidden, the same pose-estimation and tool-pose noise in
training). It predicts the same 16-step absolute tool-pose chunks, executes 8,
and is evaluated with the same scenes and closed loop (simulators run in
.venv_rs).

  .venv_vla/bin/python -m compgen.rs.vla --split k0 --seed 0
  .venv_vla/bin/python -m compgen.rs.vla --test smolvla_k0_s0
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

from .obs import OBS_DIM
from .train import (ADIM_STEP, DATA, DEV_PAIRS, DEV_SEED, EXEC, H, RESULTS, SINGLES, SPLITS, TRAIN_PAIRS,
                    Normalizer, VecEval, model_inputs, perceive, proprio_noise, summarize)
from .vla_data import CAMS, N_DEMOS, RES, RGB_DIR, STRIDE, instruction

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SIM_PYTHON = os.path.join(ROOT, ".venv_rs", "bin", "python")
OUT = os.path.join(RESULTS, "vla")
IMG_KEYS = [f"observation.images.{c}" for c in CAMS]


def make_policy(device):
    feats = {OBS_STATE: PolicyFeature(FeatureType.STATE, (OBS_DIM,))}
    feats.update({k: PolicyFeature(FeatureType.VISUAL, (3, RES, RES)) for k in IMG_KEYS})
    cfg = SmolVLAConfig(input_features=feats, output_features={ACTION: PolicyFeature(FeatureType.ACTION, (ADIM_STEP,))},
                        chunk_size=H, n_action_steps=H, max_state_dim=64, device=device)
    policy = SmolVLAPolicy(cfg)
    base = load_file(hf_hub_download("lerobot/smolvla_base", "model.safetensors"))
    own = policy.state_dict()
    keep = {k: v for k, v in base.items() if k in own and own[k].shape == v.shape}
    policy.load_state_dict(keep, strict=False)
    print(f"loaded {len(keep)}/{len(own)} tensors from smolvla_base", flush=True)
    return policy.to(device)


class Tokens:
    def __init__(self, cfg):
        self.tok = AutoTokenizer.from_pretrained(cfg.vlm_model_name)

    def __call__(self, combos, device):
        out = self.tok([instruction(c) + "\n" for c in combos], padding="longest", return_tensors="pt")
        return out["input_ids"].to(device), out["attention_mask"].bool().to(device)


def load_split(combos):
    """Raw observations, absolute action chunks, combination index and image frame for the first N_DEMOS
    demos of each combination at every STRIDE-th step (the steps that have images)."""
    obs, act, cid, frame = [], [], [], []
    for ci, c in enumerate(combos):
        d = np.load(os.path.join(DATA, f"{c}.npz"))
        index = np.load(os.path.join(RGB_DIR, f"{c}.index.npy"))
        o, a, L = d["obs"][:N_DEMOS], d["actions"][:N_DEMOS], d["lengths"][:N_DEMOS]
        a = np.concatenate([a, np.repeat(a[:, -1:], H, 1)], 1)
        for i in range(len(L)):
            for t in range(0, L[i], STRIDE):
                obs.append(o[i, t])
                act.append(a[i, t:t + H].ravel())
                cid.append(ci)
                frame.append(index[i, t // STRIDE])
    return (torch.tensor(np.array(obs)), torch.tensor(np.array(act)), np.array(cid), np.array(frame))


def to_batch(policy_obs_n, img, tok, att):
    """img: (B, 2, RES, RES, 3) uint8 tensor on the device."""
    img = img.permute(0, 1, 4, 2, 3).float() / 255.0
    batch = {OBS_STATE: policy_obs_n, OBS_LANGUAGE_TOKENS: tok, OBS_LANGUAGE_ATTENTION_MASK: att}
    batch.update({k: img[:, i] for i, k in enumerate(IMG_KEYS)})
    return batch


def make_act_fn(policy, tokens, norm, device, seed=0):
    gen = torch.Generator(device=device).manual_seed(seed)

    @torch.no_grad()
    def act(obs, imgs, combos):
        o = torch.tensor(obs, device=device)
        obs_n, _, _ = model_inputs(norm, o)
        tok, att = tokens(combos, device)
        batch = to_batch(obs_n, torch.from_numpy(imgs).to(device), tok, att)
        noise = torch.randn(len(combos), H, policy.config.max_action_dim, device=device, generator=gen)
        policy.reset()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = policy.predict_action_chunk(batch, noise=noise)
        a = norm.unact(a.float()[..., :ADIM_STEP].flatten(1))[:, :EXEC].cpu().numpy()
        a[..., 9] = np.where(a[..., 9] > 0, 1.0, -1.0)
        return a
    return act


def load_saved(tag, device="cuda"):
    policy = SmolVLAPolicy.from_pretrained(os.path.join(OUT, tag)).to(device).eval()
    norm = Normalizer.from_state(torch.load(os.path.join(OUT, tag, "norm.pt")), device)
    return policy, Tokens(policy.config), norm


def run_dev(policy, tokens, norm, combos, n_eps, workers, device):
    vec = VecEval(workers, render=True, executable=SIM_PYTHON)
    eps = [(c, DEV_SEED + 1000 * ci + i) for ci, c in enumerate(combos) for i in range(n_eps)]
    res = vec.run_fn(make_act_fn(policy, tokens, norm, device), eps)
    vec.close()
    out = {}
    for ci, c in enumerate(combos):
        out[c] = summarize(res[ci * n_eps:(ci + 1) * n_eps])
        print(f"  eval {c:6s} success {out[c]['success']:.3f}  seated {out[c]['seated']:.3f}", flush=True)
    return out


def run_test(tag, workers, device="cuda"):
    """Frozen test set (data/rs/testset.json), same scenes and horizon as compgen.rs.test_eval."""
    from .test_eval import OUT as TEST_OUT, T_TEST
    policy, tokens, norm = load_saved(tag, device)
    test = json.load(open(os.path.join(DATA, "testset.json")))
    eps = [(c, s) for c in sorted(test, key=lambda c: (len(c), c)) for s in test[c]["seeds"]]
    vec = VecEval(workers, render=True, executable=SIM_PYTHON)
    res = vec.run_fn(make_act_fn(policy, tokens, norm, device), eps, t_max=T_TEST)
    vec.close()
    per = {}
    for (c, _), r in zip(eps, res):
        per.setdefault(c, []).append(r)
    out = {c: summarize(rs) for c, rs in per.items()}
    by_k = {k: float(np.mean([out[c]["success"] for c in out if len(c) == k])) for k in (3, 4, 5, 6)}
    os.makedirs(TEST_OUT, exist_ok=True)
    json.dump({"ckpt": tag, "t_max": T_TEST, "by_size": by_k, "results": out},
              open(os.path.join(TEST_OUT, tag + ".json"), "w"), indent=1)
    print(f"TEST {tag} " + " ".join(f"k{k}={v:.3f}" for k, v in by_k.items()), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", default=None, help="evaluate a saved run (tag) on the test set and exit")
    p.add_argument("--split", default="k0", choices=list(SPLITS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval_eps", type=int, default=24)
    p.add_argument("--eval", nargs="*", default=None)
    a = p.parse_args()
    device = "cuda"
    if a.test:
        return run_test(a.test, a.workers, device)
    torch.manual_seed(a.seed)
    combos = SPLITS[a.split]
    obs, act, cid, frame = load_split(combos)
    obs, act = obs.to(device), act.to(device)
    norm = Normalizer(obs, act)
    act_n = norm.act(act).view(-1, H, ADIM_STEP)
    rgb = [np.load(os.path.join(RGB_DIR, f"{c}.npy"), mmap_mode="r") for c in combos]
    print(f"{len(obs)} samples from {combos}", flush=True)

    policy = make_policy(device)
    tokens = Tokens(policy.config)
    params = [q for q in policy.parameters() if q.requires_grad]
    print(f"trainable {sum(q.numel() for q in params) / 1e6:.1f}M / "
          f"{sum(q.numel() for q in policy.parameters()) / 1e6:.1f}M", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=1e-10)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05, final_div_factor=40)
    policy.train()
    t0 = time.time()
    for step in range(a.steps):
        idx = np.random.randint(0, len(obs), a.batch)
        img = torch.from_numpy(np.stack([rgb[cid[i]][frame[i]] for i in idx])).to(device)
        g = torch.from_numpy(idx).to(device)
        obs_n, _, _ = model_inputs(norm, proprio_noise(perceive(obs[g].clone())))
        tok, att = tokens([combos[cid[i]] for i in idx], device)
        batch = to_batch(obs_n, img, tok, att)
        batch[ACTION] = act_n[g]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = policy.forward(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f"[smolvla {a.split} s{a.seed}] step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
    train_time = time.time() - t0
    policy.eval()
    tag = f"smolvla_{a.split}_s{a.seed}"
    os.makedirs(os.path.join(OUT, tag), exist_ok=True)
    policy.save_pretrained(os.path.join(OUT, tag))
    torch.save(norm.state(), os.path.join(OUT, tag, "norm.pt"))
    del opt, params
    torch.cuda.empty_cache()
    combos_eval = a.eval if a.eval is not None else ["-"] + SINGLES + TRAIN_PAIRS + DEV_PAIRS
    res = run_dev(policy, tokens, norm, combos_eval, a.eval_eps, a.workers, device)
    json.dump({"model": "smolvla", "split": a.split, "seed": a.seed, "train_time_s": train_time, "results": res},
              open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
    mean = lambda cs: np.mean([res[c]["success"] for c in cs if c in res])
    print(f"DONE {tag} singles={mean(SINGLES):.3f} train_pairs={mean(TRAIN_PAIRS):.3f} "
          f"dev_pairs={mean(DEV_PAIRS):.3f}", flush=True)


if __name__ == "__main__":
    main()
