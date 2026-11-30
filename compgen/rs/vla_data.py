"""Camera images for the SmolVLA baseline, re-rendered from the stored demo states:
the first N_DEMOS demos of each combination, every STRIDE-th step, the overhead camera
and the wrist camera at 128x128, written as one uint8 array per combination
(frames, 2, 128, 128, 3) in data/rs_rgb/ with an index (demo, step) -> frame.

  MUJOCO_GL=egl python -m compgen.rs.vla_data --procs 12
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np

from .rules import NAMES, SHORT

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "data", "rs")
RGB_DIR = DATA + "_rgb"
N_DEMOS = 200
STRIDE = 2
CAMS = ("birdview", "robot0_eye_in_hand")
RES = 128
TEXT = {"O": "go around the post", "L": "lift the nut over the cable duct", "G": "pass through the gap between the racks",
        "I": "insert onto the tilted peg", "Y": "point the handle into the key slot",
        "F": "keep the contact force low"}


def instruction(combo):
    parts = [TEXT[c] for c in combo if c in TEXT]
    return "put the square nut on the peg" + (", " + ", ".join(parts) if parts else "") + "."


def render(env):
    return np.stack([env.sim.render(camera_name=c, width=RES, height=RES)[::-1] for c in CAMS])


def _work(args):
    combo, seeds, states, lengths = args
    from .expert import make_env
    global _env
    if "_env" not in globals():
        _env = make_env(has_offscreen_renderer=True)
    out = []
    for seed, st, L in zip(seeds, states, lengths):
        _env.set_task("" if combo == "-" else combo, int(seed))
        _env.reset()
        frames = []
        for t in range(0, L, STRIDE):
            _env.sim.set_state_from_flattened(st[t])
            _env.sim.forward()
            frames.append(render(_env))
        out.append(np.stack(frames))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--combos", nargs="+", default=["-"] + list(SHORT) + ["OL", "OI", "OF", "LG", "LY", "GI", "GF", "IY", "YF"])
    p.add_argument("--procs", type=int, default=12)
    a = p.parse_args()
    os.makedirs(RGB_DIR, exist_ok=True)
    with Pool(a.procs, maxtasksperchild=8) as pool:      # robosuite resets leak renderer memory
        for c in a.combos:
            path = os.path.join(RGB_DIR, f"{c}.npy")
            if os.path.exists(path):
                continue
            d = np.load(os.path.join(DATA, f"{c}.npz"))
            n = min(N_DEMOS, len(d["lengths"]))
            S, L, seeds = d["states"][:n], d["lengths"][:n], d["seeds"][:n]
            counts = (L + STRIDE - 1) // STRIDE
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            k = int(counts.sum())
            # written straight to a memory-mapped file: a combination's frames (~2.5 GB) are never held in RAM
            out = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.uint8,
                                            shape=(k, len(CAMS), RES, RES, 3))
            jobs = [(c, seeds[i:i + 4], S[i:i + 4], L[i:i + 4]) for i in range(0, n, 4)]
            for j, chunk in enumerate(pool.imap(_work, jobs)):
                for m, f in enumerate(chunk):
                    i = 4 * j + m
                    out[starts[i]:starts[i] + len(f)] = f
            out.flush()
            del out
            index = np.zeros((n, int(counts.max())), np.int64) - 1
            for i in range(n):
                index[i, :counts[i]] = np.arange(starts[i], starts[i] + counts[i])
            os.replace(path + ".tmp.npy", path)
            np.save(os.path.join(RGB_DIR, f"{c}.index.npy"), index)
            print(f"RGB {c}: {n} demos, {k} frames", flush=True)


if __name__ == "__main__":
    main()
