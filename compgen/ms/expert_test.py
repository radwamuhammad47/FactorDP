"""Expert success (feasibility ceiling) on the fresh test set, one batch per
combination and object set, same scene seeds as the policy test.

  python -m compgen.ms.expert_test
"""
import argparse
import json
import os

import gymnasium as gym
import torch

from .collect import collect
from .testset import DEV, OBJ_SETS, TEST_COMBOS, TEST_SEED

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "ms_test")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--expert", default="opt", choices=["opt", "plan"])
    a = p.parse_args()
    planner = None
    if a.expert == "plan":
        from .planner import plan_search as planner
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "expert.json" if a.expert == "opt" else "expert_plan.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for obj_set in OBJ_SETS:
        env = gym.make("ConstrainedCarry-v1", num_envs=128, obs_mode="state_dict", control_mode="pd_joint_pos",
                       sim_backend="gpu", obj_set=obj_set)
        for i, c in enumerate(DEV + TEST_COMBOS):
            key = f"{obj_set}/{c}"
            if key in res:
                continue
            ci = (DEV + TEST_COMBOS).index(c)
            d = collect(env, c, 128, seed0=TEST_SEED + 100 * ci, max_batches=1, planner=planner)
            res[key] = d["expert_success"]
            print(f"EXPERT {key} {res[key]:.3f}", flush=True)
            json.dump(res, open(path, "w"), indent=1)
        env.close()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
