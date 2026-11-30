"""Camera images for the SmolVLA baseline, re-rendered from the stored demo states:
the first N_DEMOS demos of each combination, every STRIDE-th step, both 128x128
cameras, written as a uint8 memmap (n, T/STRIDE, 2, 128, 128, 3) in data/ms_rgb/.
Image index k shows the pre-action observation of step STRIDE * k (same one-step
shift as train.build_dataset).

  python -m compgen.ms.vla_data --combos - O L G I Y S OL OI OY LG LI GY GS IY YS
"""
import argparse
import os

import gymnasium as gym
import numpy as np
import torch

from . import env as E
from .collect import OUT as DATA_DIR

RGB_DIR = DATA_DIR + "_rgb"
N_DEMOS = 200
STRIDE = 2
CAMS = ("cam_left", "cam_right")
TEXT = {"O": "go around the pillar", "L": "lift it over the low bar", "G": "pass through the doorway",
        "I": "insert it into the tilted cup", "Y": "turn it to match the arrow", "S": "keep it sliding on the table"}


def instruction(combo):
    parts = [TEXT[c] for c in combo if c in TEXT]
    return "carry the object to the green target" + (", " + ", ".join(parts) if parts else "") + "."


def images(obs):
    return torch.stack([obs["sensor_data"][c]["rgb"] for c in CAMS], 1)          # (B, 2, H, W, 3) uint8


@torch.no_grad()
def render_combo(env, combo):
    u = env.unwrapped
    d = torch.load(os.path.join(DATA_DIR, f"{combo}.pt"))
    n, T = min(N_DEMOS, d["state"].shape[0]), d["state"].shape[1]
    steps = list(range(0, T, STRIDE))
    path = os.path.join(RGB_DIR, f"{combo}.npy")
    out = np.lib.format.open_memmap(path + ".tmp", mode="w+", dtype=np.uint8, shape=(n, len(steps), 2, 128, 128, 3))
    n_obj = len(E.OBJECTS)
    per = u.num_envs // n_obj
    queues = [(d["obj_id"][:n] == k).nonzero(as_tuple=True)[0].tolist() for k in range(n_obj)]
    while any(queues):
        slot_demo = torch.full((u.num_envs,), -1, dtype=torch.long)
        for k in range(n_obj):
            take, queues[k] = queues[k][:per], queues[k][per:]
            for j, i in enumerate(take):
                slot_demo[k + n_obj * j] = i
        used = (slot_demo >= 0).nonzero(as_tuple=True)[0]
        src = slot_demo.clamp(min=0)
        for k, t in enumerate(steps):
            u.set_state(d["state"][src, max(t - 1, 0)].float().to(u.device))
            out[slot_demo[used].numpy(), k] = images(u.get_obs())[used].cpu().numpy()
    out.flush()
    del out
    os.replace(path + ".tmp", path)
    return n, len(steps)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--combos", nargs="+", required=True)
    a = p.parse_args()
    os.makedirs(RGB_DIR, exist_ok=True)
    env = gym.make("ConstrainedCarry-v1", num_envs=128, obs_mode="rgb", control_mode="pd_joint_pos", sim_backend="gpu")
    env.reset(seed=0)
    for c in a.combos:
        if os.path.exists(os.path.join(RGB_DIR, f"{c}.npy")):
            continue
        print(f"RGB {c} {render_combo(env, c)}", flush=True)


if __name__ == "__main__":
    main()
