"""Render closed-loop rollouts of trained policies side by side, same scenes.

  python -m compgen.ms.video --combo LY --runs mono_tf_k0_s0 factorized_local_k0_s0
"""
import argparse
import os

import gymnasium as gym
import imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from ..models import DDPM
from . import env as E  # noqa: F401  (registers the env)
from .test import ALL, load_policy, obs_setup
from .testset import TEST_SEED
from .train import RESULTS, evaluate

VIDEOS = os.path.join(RESULTS, "..", "videos")
LABEL = {"mono_tf": "Transformer", "dp_unet": "Diffusion Policy UNet", "mono_mlp": "MLP", "dp3": "DP3",
         "factorized": "Factorized, full obs", "factorized_local_unscoped": "Ours: local obs",
         "factorized_local": "Ours", "interact_pair": "Ours + interaction"}


def label(tag):
    """'ms_plan/mono_tf_k9_s0' -> 'Transformer k9 (planner demos)'."""
    name = tag.split("/")[-1]
    base, _, rest = name.rpartition("_s")
    model, split = (base.rsplit("_", 1) if base.rsplit("_", 1)[-1] in ("k0", "k9") else (base, "k9"))
    src = " (planner demos)" if "plan" in tag else ""
    data = "singles only" if split == "k0" else "singles+pairs"
    return f"{LABEL.get(model, model)}, {data}{src}"


def rollout(tag, combo, n, device, obj_set="train", test=False):
    """Run the standard eval on n envs while capturing every rendered frame.
    test=True uses the frozen test-set scene seed of the combination."""
    model, norm = load_policy(tag, device)
    obs_mode, obs_fn = obs_setup(model, norm)
    env = gym.make("ConstrainedCarry-v1", num_envs=n, obs_mode=obs_mode, control_mode="pd_joint_pos",
                   sim_backend="gpu", render_mode="rgb_array", obj_set=obj_set)
    frames, step = [], env.step

    def rec_step(a):
        out = step(a)
        frames.append(env.render().cpu().numpy())
        return out

    env.step = rec_step
    seeds = [TEST_SEED + 100 * ALL.index(combo)] if test else None
    res = evaluate(model, DDPM(device=device), norm, env, [combo], seeds=seeds, obs_fn=obs_fn)
    ok = env.unwrapped.evaluate()["success"].cpu().numpy()
    env.close()
    return label(tag), np.stack(frames), ok, res[combo]["success"]


def caption(img, text, ok=None):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    d.text((6, 5), text, fill=(255, 255, 255))
    if ok is not None:
        col = (40, 180, 60) if ok else (210, 50, 50)
        d.rectangle([im.width - 70, 0, im.width, 22], fill=col)
        d.text((im.width - 62, 5), "SUCCESS" if ok else "FAIL", fill=(255, 255, 255))
    return np.asarray(im)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--combo", default="LY")
    p.add_argument("--runs", nargs="+", default=["mono_tf_k0_s0", "factorized_local_k0_s0"])
    p.add_argument("--n", type=int, default=3, help="episodes (rows) per model")
    p.add_argument("--obj_set", default="train", choices=["train", "novel"])
    p.add_argument("--test", action="store_true", help="use the frozen test-set scene for this combination")
    p.add_argument("--name", default=None, help="output file name (without .mp4)")
    a = p.parse_args()
    os.makedirs(VIDEOS, exist_ok=True)
    cols = []
    for tag in a.runs:
        name, fr, ok, rate = rollout(tag, a.combo, a.n, "cuda", a.obj_set, a.test)
        print(f"{tag} {a.combo}: success over {a.n} episodes = {rate:.2f}", flush=True)
        T = fr.shape[0]
        rows = [np.stack([caption(fr[t, i], f"{name} | {a.combo}" + (" | novel obj" if a.obj_set == "novel" else ""),
                                  ok[i] if t > T - 40 else None) for t in range(T)])
                for i in range(a.n)]
        cols.append(np.concatenate(rows, 1))                       # stack episodes vertically
    T = min(c.shape[0] for c in cols)
    video = np.concatenate([c[:T] for c in cols], 2)               # models side by side
    video = np.concatenate([video, np.repeat(video[-1:], 20, 0)])  # hold last frame
    out = os.path.join(VIDEOS, (a.name or f"{a.combo}_{'_vs_'.join(r.replace('/', '-') for r in a.runs)}") + ".mp4")
    imageio.mimsave(out, list(video), fps=20)
    print("saved", os.path.abspath(out))


if __name__ == "__main__":
    main()
