"""Frozen test set for WorkcellAssembly: every combination of three or more rules
(42), each with N scenes on which the expert succeeds (so every test scene is
feasible), plus the expert's success rate over all scenes tried (the ceiling
reported with the results).

  MUJOCO_GL=egl python -m compgen.rs.testset --n 20 --procs 14
"""
import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool

from .collect import SEED_STRIDE

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "rs", "testset.json")
TEST_SEED = 9_000_000


def _worker(args):
    combo, seed = args
    from .expert import make_env, run_expert
    global _env
    if "_env" not in globals():
        _env = make_env(has_offscreen_renderer=False)
    try:
        info, rec = run_expert(_env, combo, seed)
    except Exception as e:
        return combo, seed, False, f"error {type(e).__name__}", 0
    return combo, seed, bool(info["success"]), info.get("reason") or "", len(rec.actions)


def main():
    from .env import SHORT
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--procs", type=int, default=14)
    a = p.parse_args()
    combos = ["".join(c) for k in range(3, len(SHORT) + 1) for c in itertools.combinations(SHORT, k)]
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    with Pool(a.procs) as pool:
        for ci, combo in enumerate(combos):
            if combo in out:
                continue
            t0, scenes, tried, reasons, lengths, nxt = time.time(), [], 0, {}, [], 0
            while len(scenes) < a.n and tried < 20 * a.n:
                batch = [(combo, TEST_SEED + ci * SEED_STRIDE + nxt + i) for i in range(a.procs)]
                nxt += len(batch)
                for c, seed, ok, why, L in pool.imap(_worker, batch):
                    tried += 1
                    if ok:
                        if len(scenes) < a.n:
                            scenes.append(seed)
                            lengths.append(L)
                    else:
                        reasons[why or "failed_execution"] = reasons.get(why or "failed_execution", 0) + 1
            n_ok = tried - sum(reasons.values())
            out[combo] = {"seeds": scenes, "tried": tried, "expert_success": n_ok / tried, "reasons": reasons,
                          "expert_steps_max": max(lengths, default=0)}
            json.dump(out, open(OUT, "w"), indent=1)
            print(f"{combo}: {len(scenes)} scenes, expert {n_ok}/{tried} ({time.time() - t0:.0f}s) "
                  f"max steps {max(lengths, default=0)} {reasons}", flush=True)


if __name__ == "__main__":
    main()
