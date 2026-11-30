"""Policy observations for WorkcellAssembly, computed from recorded simulator
states. Only what a real cell provides is included:

  proprio   joint positions (7), finger positions (2), tool pose by forward
            kinematics (3 + rot6d 6), wrist force/torque (6)
  objects   pose estimates of the nut (3 + 6) and the peg (base 3 + rot6d 6),
            the key direction (2), and each fixture's pose and size from its
            CAD-registered detection (post xy 2, duct y/h 2, gap xy/w/h 4)
  task      the active rules (6) and the episode time (1)

Fixture entries are zero when the fixture is absent. Pose-estimation noise is
added at training time (see compgen.rs.data), so stored values are exact.

  MUJOCO_GL=egl python -m compgen.rs.obs --procs 12      # data/rs/*.npz -> data/rs/obs/*.npz
"""
import argparse
import glob
import os
from multiprocessing import Pool

import numpy as np

from .rules import SHORT, combo_mask

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "rs")
T_NORM = 400.0                                   # episode-time normaliser (steps)
LAYOUT = [("q", 7), ("fingers", 2), ("tool_p", 3), ("tool_r", 6), ("ft", 6),
          ("nut_p", 3), ("nut_r", 6), ("peg_p", 3), ("peg_r", 6), ("key", 2),
          ("post", 2), ("duct", 2), ("gap", 4), ("mask", 6), ("t", 1)]
SLICE, _o = {}, 0
for _k, _n in LAYOUT:
    SLICE[_k] = slice(_o, _o + _n)
    _o += _n
OBS_DIM = _o


def rot6d(R):
    """First two columns of a rotation matrix."""
    return np.concatenate([R[:, 0], R[:, 1]])


def scene_obs(env):
    """Episode-constant part (peg, key, fixtures, mask) of the observation."""
    p, c = env.p, env.combo
    o = np.zeros(OBS_DIM, np.float32)
    o[SLICE["peg_p"]] = [*p["peg_xy"], 0.82]
    o[SLICE["peg_r"]] = rot6d(env.peg_rotation().as_matrix())
    if "Y" in c:
        o[SLICE["key"]] = [np.cos(p["key_yaw"]), np.sin(p["key_yaw"])]
    if "O" in c:
        o[SLICE["post"]] = p["post_xy"]
    if "L" in c:
        o[SLICE["duct"]] = [p["duct_y"], p["duct_h"]]
    if "G" in c:
        o[SLICE["gap"]] = [*p["gap_xy"], p["gap_w"], p["rack_h"]]
    o[SLICE["mask"]] = combo_mask(c)
    return o


def step_obs(env, base, t):
    """Full observation at the env's current state; base: scene_obs(env)."""
    from .expert import tool_pose
    o = base.copy()
    d, r = env.sim.data, env.robots[0]
    o[SLICE["q"]] = d.qpos[r._ref_joint_pos_indexes]
    o[SLICE["fingers"]] = d.qpos[r._ref_gripper_joint_pos_indexes["right"]]
    tp, tR = tool_pose(env)
    o[SLICE["tool_p"]], o[SLICE["tool_r"]] = tp, rot6d(tR)
    o[SLICE["ft"]] = np.r_[r.ee_force["right"], r.ee_torque["right"]]
    np_, nR = env.nut_pose()
    o[SLICE["nut_p"]], o[SLICE["nut_r"]] = np_, rot6d(nR)
    o[SLICE["t"]] = t / T_NORM
    return o


def _demo_obs(args):
    combo, seed, states, length = args
    global _env
    if "_env" not in globals():
        from .expert import make_env
        _env = make_env(has_offscreen_renderer=False)
    env = _env
    env.set_task(combo, int(seed))
    env.reset()
    base = scene_obs(env)
    out = np.zeros((len(states), OBS_DIM), np.float32)
    for t, s in enumerate(states):
        env.sim.set_state_from_flattened(s)
        env.sim.forward()
        out[t] = step_obs(env, base, min(t, length - 1))
    return out


def build(path, procs):
    d = np.load(path)
    combo = str(d["combo"])
    combo = "" if combo == "-" else combo
    jobs = [(combo, s, st, L) for s, st, L in zip(d["seeds"], d["states"], d["lengths"])]
    with Pool(procs) as pool:
        obs = np.stack(pool.map(_demo_obs, jobs, chunksize=4))
    out = os.path.join(os.path.dirname(path), "obs", os.path.basename(path))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, obs=obs, actions=d["actions"], lengths=d["lengths"], seeds=d["seeds"], combo=d["combo"])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--procs", type=int, default=12)
    p.add_argument("--combos", nargs="*", default=None)
    a = p.parse_args()
    paths = sorted(glob.glob(os.path.join(OUT, "*.npz")))
    if a.combos:
        paths = [q for q in paths if os.path.basename(q)[:-4] in a.combos]
    for q in paths:
        out = os.path.join(OUT, "obs", os.path.basename(q))
        if os.path.exists(out):
            continue
        print("obs", build(q, a.procs), flush=True)


if __name__ == "__main__":
    main()
