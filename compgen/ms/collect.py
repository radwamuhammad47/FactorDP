"""Collect expert demonstrations in ConstrainedCarry-v1.

  python -m compgen.ms.collect --combos - O L G I Y S OL OI ... --n 400

Each successful episode stores, per policy step: low-dim observation (recorded
*after* the step's action executes; train.build_dataset re-aligns it), TCP target
action (x, y, z, yaw, tilt_x, tilt_y, grip) and the full sim state (for
re-rendering point clouds later). One file per combo in data/ms/.
"""
import argparse
import os
import time

import gymnasium as gym
import torch

from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix

from . import env as E  # noqa: F401  (registers the env)
from .expert import K_CARRY, N_RELEASE, N_RETREAT, execute_carry, plan_carry, scripted_pick

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "ms")
T_POLICY = K_CARRY + N_RELEASE + N_RETREAT

SINGLES = ["O", "L", "G", "I", "Y", "S"]
TRAIN_PAIRS = ["OL", "OI", "OY", "LG", "LI", "GY", "GS", "IY", "YS"]
HELDOUT_PAIRS = ["OG", "LY", "GI", "OS"]
HELDOUT_TRIPLE = ["OGY"]


def lowdim_obs(u, t):
    """Proprio + object + task. Constraint params/mask are returned separately."""
    R = quaternion_to_matrix(u.agent.tcp.pose.q)
    yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    approach = R[:, :, 2]                       # TCP z axis in world (down when upright)
    obj = u.obj.pose.raw_pose
    return torch.cat([
        u.agent.tcp.pose.p, torch.cos(2 * yaw)[:, None], torch.sin(2 * yaw)[:, None], approach,
        u.agent.robot.get_qpos()[:, -2:].sum(-1, keepdim=True),          # gripper opening
        obj[:, :3] - u.agent.tcp.pose.p, obj[:, 3:], u.obj_half,
        u.goal_xy, torch.full_like(yaw[:, None], t / T_POLICY),
    ], -1)


def collect(env, combo, n_target, seed0, max_batches=40, planner=None):
    u = env.unwrapped
    store = {k: [] for k in ["obs", "act", "state", "params", "mask", "obj_id"]}
    kept, tried, succ, b = 0, 0, 0, 0
    t0 = time.time()
    while kept < n_target and b < max_batches:
        env.reset(seed=seed0 + b, options={"combo": "" if combo == "-" else combo})
        yaw = scripted_pick(env)
        u.activate_fixtures()
        Pt, yw, tl, _ = (planner or plan_carry)(u, yaw, iters=1000)
        obs, act, st = [], [], []
        step = [0]

        def rec(o, a):
            obs.append(lowdim_obs(u, step[0]))
            act.append(a)
            st.append(u.get_state())
            step[0] += 1

        info = execute_carry(env, Pt, yw, tl, record=rec)
        ok = info["success"]
        idx = ok.nonzero(as_tuple=True)[0][: n_target - kept]
        store["obs"].append(torch.stack(obs, 1)[idx].cpu())
        store["act"].append(torch.stack(act, 1)[idx].cpu())
        store["state"].append(torch.stack(st, 1)[idx].cpu().half())
        store["params"].append(u.cparams[idx].cpu())
        store["mask"].append(u.cmask[idx].cpu())
        store["obj_id"].append((idx % len(E.OBJECTS)).cpu())
        kept += len(idx)
        tried += u.num_envs
        succ += int(ok.sum())
        b += 1
        print(f"  {combo}: batch {b} success {ok.float().mean():.2f} kept {kept}/{n_target} ({time.time() - t0:.0f}s)", flush=True)
    data = {k: torch.cat(v) for k, v in store.items()}
    data["expert_success"] = succ / max(tried, 1)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--combos", nargs="+", default=["-"] + SINGLES + TRAIN_PAIRS)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--num_envs", type=int, default=128)
    p.add_argument("--expert", default="opt", choices=["opt", "plan"],
                   help="opt: trajectory optimisation with summed costs; plan: grid search planner")
    a = p.parse_args()
    out = OUT if a.expert == "opt" else OUT + "_plan"
    planner = None
    if a.expert == "plan":
        from .planner import plan_search as planner
    os.makedirs(out, exist_ok=True)
    env = gym.make("ConstrainedCarry-v1", num_envs=a.num_envs, obs_mode="state_dict",
                   control_mode="pd_joint_pos", sim_backend="gpu")
    for i, combo in enumerate(a.combos):
        path = os.path.join(out, f"{combo}.pt")
        if os.path.exists(path):
            print("skip", combo)
            continue
        data = collect(env, combo, a.n, seed0=10000 * (i + 1), planner=planner)
        torch.save(data, path)
        print(f"DONE {combo}: {data['obs'].shape[0]} demos, expert success {data['expert_success']:.2f}", flush=True)


if __name__ == "__main__":
    main()
