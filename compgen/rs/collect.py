"""Collect expert demonstrations for WorkcellAssembly in parallel processes.

For every constraint combination, scene seeds are tried in order until N
successful demonstrations exist; every attempt and its outcome (success, or
the failure reason: no feasible plan, contact, not seated, ...) is logged, so
the expert's success rate on feasible scenes can be reported. A demonstration
stores, before every action, the simulator state (images and point clouds are
rendered from states later) and the live policy observation, and the action
(absolute tool position, tool rot6d, gripper).

  MUJOCO_GL=egl python -m compgen.rs.collect --combos "" O L G I Y F --n 400 --procs 14
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "rs")
SEED_STRIDE = 100_000          # combination k uses scene seeds k * SEED_STRIDE + i


def _worker(args):
    combo, seed = args
    from .expert import make_env, run_expert
    global _env
    if "_env" not in globals():
        _env = make_env(has_offscreen_renderer=False)
    t = time.time()
    try:
        info, rec = run_expert(_env, combo, seed)
    except Exception as e:                      # a crashed simulation counts as a failed attempt
        return combo, seed, {"success": False, "reason": f"error {type(e).__name__}"}, None
    info = {k: (v if isinstance(v, (bool, int, float, str, type(None))) else str(v)) for k, v in info.items()}
    info["time"] = time.time() - t
    demo = None
    if info["success"]:
        demo = {"states": np.array(rec.states), "actions": np.array(rec.actions, dtype=np.float32),
                "obs": np.array(rec.obs, dtype=np.float32)}
    return combo, seed, info, demo


def collect(combos, n, procs, out=OUT, combo_index=None):
    os.makedirs(out, exist_ok=True)
    with Pool(procs) as pool:
        for combo in combos:
            name = combo or "-"
            path = os.path.join(out, f"{name}.npz")
            if os.path.exists(path):
                print(f"skip {name}: exists", flush=True)
                continue
            k = combo_index(combo)
            demos, log, next_seed = [], [], 0
            t0 = time.time()
            while len(demos) < n:
                batch = [(combo, k * SEED_STRIDE + next_seed + i) for i in range(procs * 2)]
                next_seed += len(batch)
                for c, seed, info, demo in pool.imap(_worker, batch):
                    log.append({"seed": seed, **info})
                    if demo is not None and len(demos) < n:
                        demos.append((seed, demo))
                ok = sum(r["success"] for r in log)
                print(f"{name}: {len(demos)}/{n} demos, {ok}/{len(log)} attempts ok ({time.time() - t0:.0f}s)",
                      flush=True)
            T = max(len(d["actions"]) for _, d in demos)
            S = demos[0][1]["states"].shape[1]
            states = np.zeros((n, T, S))
            actions = np.zeros((n, T, demos[0][1]["actions"].shape[1]), np.float32)
            obs = np.zeros((n, T, demos[0][1]["obs"].shape[1]), np.float32)
            lengths = np.zeros(n, np.int32)
            for i, (_, d) in enumerate(demos):
                L = len(d["actions"])
                states[i, :L], actions[i, :L], obs[i, :L], lengths[i] = d["states"], d["actions"], d["obs"], L
                # hold the last step
                states[i, L:], actions[i, L:], obs[i, L:] = d["states"][-1], d["actions"][-1], d["obs"][-1]
            np.savez_compressed(path, states=states, actions=actions, obs=obs, lengths=lengths,
                                seeds=np.array([s for s, _ in demos]), combo=name)
            reasons = {}
            for r in log:
                key = "success" if r["success"] else r.get("reason") or "failed_execution"
                reasons[key] = reasons.get(key, 0) + 1
            json.dump({"combo": name, "attempts": len(log), "reasons": reasons, "log": log},
                      open(os.path.join(out, f"{name}.log.json"), "w"), indent=0)
            print(f"SAVED {name} {n} demos, outcomes {reasons}", flush=True)


def main():
    from .env import SHORT
    p = argparse.ArgumentParser()
    p.add_argument("--combos", nargs="+", default=[""] + list(SHORT))
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--procs", type=int, default=14)
    a = p.parse_args()
    combos = ["" if c == "-" else c for c in a.combos]
    # a fixed index per combination keeps scene seeds disjoint across combinations and runs
    import itertools
    allc = [""] + ["".join(c) for k in range(1, len(SHORT) + 1) for c in itertools.combinations(SHORT, k)]
    collect(combos, a.n, a.procs, combo_index=allc.index)


if __name__ == "__main__":
    main()
