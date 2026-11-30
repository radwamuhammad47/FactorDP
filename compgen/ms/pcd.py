"""Point clouds for the DP3 baseline: crop the fused two-camera cloud to the
workspace, drop the table, and farthest-point-sample N_PTS points. Training clouds
are re-rendered from the simulator states stored with each demonstration.

  python -m compgen.ms.pcd --combos - O L G I Y S OL OI OY LG LI GY GS IY YS
"""
import argparse
import os

import gymnasium as gym
import torch

from . import env as E
from .collect import OUT as DATA_DIR

N_PTS = 512
PCD_DIR = DATA_DIR + "_pcd"
LO = (-0.35, -0.42, 0.003)
HI = (0.30, 0.42, 0.45)


def fps(x, k):
    """Batched farthest-point sampling. x (B, P, 3) -> (B, k, 3)."""
    B, P, _ = x.shape
    idx = torch.zeros(B, k, dtype=torch.long, device=x.device)
    dist = torch.full((B, P), float("inf"), device=x.device)
    far = torch.zeros(B, dtype=torch.long, device=x.device)
    ar = torch.arange(B, device=x.device)
    for i in range(k):
        idx[:, i] = far
        d = ((x - x[ar, far][:, None]) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(1)
    return x[ar[:, None], idx]


def cloud(obs, gen=None, pre=4096):
    """ManiSkill pointcloud obs -> (B, N_PTS, 3) cropped, table-free, FPS-sampled."""
    xyzw = obs["pointcloud"]["xyzw"]
    p = xyzw[..., :3]
    lo, hi = torch.tensor(LO, device=p.device), torch.tensor(HI, device=p.device)
    valid = (xyzw[..., 3] > 0) & (p > lo).all(-1) & (p < hi).all(-1)
    score = torch.rand(valid.shape, device=p.device, generator=gen)
    score = torch.where(valid, score, -1.0)
    sub = score.topk(pre, dim=1).indices                       # random valid subset (invalid only if too few)
    pts = torch.gather(p, 1, sub[..., None].expand(-1, -1, 3))
    return fps(pts, N_PTS)


@torch.no_grad()
def render_combo(env, combo):
    """Clouds for every stored state of a demo file: (n, T, N_PTS, 3) float16."""
    u = env.unwrapped
    d = torch.load(os.path.join(DATA_DIR, f"{combo}.pt"))
    n, T = d["state"].shape[:2]
    n_obj = len(E.OBJECTS)
    per = u.num_envs // n_obj
    # slot s holds object s % n_obj, so each demo goes to a slot with its own object
    queues = [(d["obj_id"] == k).nonzero(as_tuple=True)[0].tolist() for k in range(n_obj)]
    out = torch.zeros(n, T, N_PTS, 3, dtype=torch.float16)
    gen = torch.Generator(device=u.device).manual_seed(0)
    while any(queues):
        slot_demo = torch.full((u.num_envs,), -1, dtype=torch.long)
        for k in range(n_obj):
            take, queues[k] = queues[k][:per], queues[k][per:]
            for j, i in enumerate(take):
                slot_demo[k + n_obj * j] = i
        used = (slot_demo >= 0).nonzero(as_tuple=True)[0]
        src = slot_demo.clamp(min=0)
        for t in range(T):
            st = d["state"][src, t].float().to(u.device)
            u.set_state(st)
            pc = cloud(u.get_obs(), gen)
            out[slot_demo[used], t] = pc[used].half().cpu()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--combos", nargs="+", required=True)
    a = p.parse_args()
    os.makedirs(PCD_DIR, exist_ok=True)
    env = gym.make("ConstrainedCarry-v1", num_envs=128, obs_mode="pointcloud", control_mode="pd_joint_pos",
                   sim_backend="gpu")
    env.reset(seed=0)
    for c in a.combos:
        path = os.path.join(PCD_DIR, f"{c}.pt")
        if os.path.exists(path):
            continue
        pc = render_combo(env, c)
        torch.save(pc, path)
        print(f"PCD {c} {tuple(pc.shape)}", flush=True)


if __name__ == "__main__":
    main()
