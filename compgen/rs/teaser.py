"""Teaser images of WorkcellAssembly: the cell at reset under several rule combinations, from an oblique
free camera (visual geoms only), written to results/rs/figs/teaser_<combo>.png.

  MUJOCO_GL=egl python -m compgen.rs.teaser
"""
import os

import imageio
import mujoco
import numpy as np

from .expert import make_env
from .train import RESULTS

COMBOS = {"-": 3, "OIY": 11, "LGF": 5, "OLYF": 2}
VIEW = dict(lookat=(-0.05, 0.0, 0.88), distance=0.95, azimuth=235.0, elevation=-32.0)


def render(env, w=640, h=480):
    m, d = env.sim.model._model, env.sim.data._data
    r = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = VIEW["lookat"]
    cam.distance, cam.azimuth, cam.elevation = VIEW["distance"], VIEW["azimuth"], VIEW["elevation"]
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = 1                       # robosuite: group 0 = collision, group 1 = visual
    r.update_scene(d, camera=cam, scene_option=opt)
    img = r.render()
    r.close()
    return img


def main():
    out = os.path.join(RESULTS, "figs")
    os.makedirs(out, exist_ok=True)
    env = make_env(has_offscreen_renderer=True)
    for combo, seed in COMBOS.items():
        env.set_task("" if combo == "-" else combo, seed)
        env.reset()
        name = "none" if combo == "-" else combo
        imageio.imwrite(os.path.join(out, f"teaser_{name}.png"), render(env))
    print("done", flush=True)


if __name__ == "__main__":
    main()
