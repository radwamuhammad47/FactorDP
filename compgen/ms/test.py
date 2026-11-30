"""One-shot evaluation of trained checkpoints on the frozen test set: every test
combination with training and novel objects, plus the dev combinations with novel
objects. Scenes match expert_test.py (same seeds).

  python -m compgen.ms.test --tags mono_tf_k0_s0 interact_pair_s0
"""
import argparse
import json
import os

import gymnasium as gym
import torch

from ..models import DDPM
from .collect import lowdim_obs
from .dp3 import DP3, pcd_obs_fn
from .interact import FactorizedInteract
from .testset import DEV, OBJ_SETS, TEST_COMBOS, TEST_SEED
from .train import ADIM_STEP, H, OBS_DIM, RESULTS, Normalizer, build_model, evaluate
from . import env as E

OUT = os.path.join(RESULTS, "..", "ms_test")
ALL = DEV + TEST_COMBOS


def load_policy(tag, device="cuda"):
    """Checkpoint tag -> (model, norm). A bare tag is looked up in results/ms then
    results/ms_int; "dir/tag" names the results subdirectory (e.g. ms_plan/...)."""
    dirs = [tag.split("/")[0]] if "/" in tag else ["ms", "ms_int"]
    name = tag.split("/")[-1]
    path = next(p for p in (os.path.join(RESULTS, "..", d, name + ".pt") for d in dirs) if os.path.exists(p))
    ck = torch.load(path, map_location=device)
    if "mode" in ck:
        m = FactorizedInteract(H * ADIM_STEP, obs_dim=OBS_DIM, nc=E.NC, pdim=E.PDIM, mode=ck["mode"])
    elif ck.get("arch") == "dp3":
        m = DP3(H * ADIM_STEP)
    else:
        m = build_model(ck.get("arch", name.rsplit("_", 2)[0]))
    m = m.to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, Normalizer.from_state(ck["norm"], device)


def obs_setup(model, norm):
    """(obs_mode, obs_fn) for evaluate: DP3 needs rendered point clouds."""
    if isinstance(model, DP3):
        return "pointcloud", pcd_obs_fn(norm)
    return "state_dict", lowdim_obs


def run(tag, obj_sets=OBJ_SETS):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, tag.replace("/", "__") + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    model, norm = load_policy(tag)
    obs_mode, obs_fn = obs_setup(model, norm)
    ddpm = DDPM(device="cuda")
    for obj_set in obj_sets:
        combos = [c for c in (TEST_COMBOS if obj_set == "train" else ALL) if f"{obj_set}/{c}" not in res]
        if not combos:
            continue
        env = gym.make("ConstrainedCarry-v1", num_envs=128, obs_mode=obs_mode, control_mode="pd_joint_pos",
                       sim_backend="gpu", obj_set=obj_set)
        for c in combos:          # one combo at a time so partial results survive interruption
            r = evaluate(model, ddpm, norm, env, [c], seeds=[TEST_SEED + 100 * ALL.index(c)], obs_fn=obs_fn)
            res[f"{obj_set}/{c}"] = r[c]
            json.dump(res, open(path, "w"), indent=1)
        env.close()
        torch.cuda.empty_cache()
    t = [res[f"train/{c}"]["success"] for c in TEST_COMBOS]
    n = [res[f"novel/{c}"]["success"] for c in TEST_COMBOS]
    print(f"TEST {tag} train_obj={sum(t) / len(t):.3f} novel_obj={sum(n) / len(n):.3f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+", required=True)
    a = p.parse_args()
    for tag in a.tags:
        run(tag)


if __name__ == "__main__":
    main()
