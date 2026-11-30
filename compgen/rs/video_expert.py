"""Render expert demonstrations of WorkcellAssembly (front + top + wrist views).

  MUJOCO_GL=egl python -m compgen.rs.video_expert --combos "" O G I Y F OLG --out results/rs/videos/expert.mp4
"""
import argparse

import cv2
import imageio
import numpy as np

from .env import NAMES, SHORT
from .expert import make_env, run_expert


def caption(img, text):
    img = np.ascontiguousarray(img)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--combos", nargs="+", default=["", "O", "G", "I", "Y", "F", "OLG"])
    p.add_argument("--out", default="results/rs/videos/expert.mp4")
    p.add_argument("--max_seed", type=int, default=20)
    a = p.parse_args()
    env = make_env()
    frames = []
    for combo in a.combos:
        for seed in range(a.max_seed):
            info, rec = run_expert(env, combo, seed)
            if info["success"]:
                break
        rules = ", ".join(NAMES[SHORT.index(c)] for c in combo) or "no rules"
        print(combo or "-", "seed", seed, info["success"], flush=True)
        for st in rec.states[::2] + [rec.states[-1]] * 10:
            env.sim.set_state_from_flattened(st)
            env.sim.forward()
            views = [env.sim.render(camera_name=c, width=360, height=360)[::-1]
                     for c in ("frontview", "birdview", "robot0_eye_in_hand")]
            frames.append(caption(np.concatenate(views, 1), f"Rules: {rules}"))
    imageio.mimsave(a.out, frames, fps=20, macro_block_size=8)


if __name__ == "__main__":
    main()
