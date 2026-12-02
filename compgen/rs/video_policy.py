"""Rollout videos for the project page: FactorDP vs Diffusion Policy on unseen combinations, the expert
ablation in post + duct scenes, adding a constraint (H4), failure cases, and scripted demonstrations.

Two phases, so that the policies run on the CPU and only the replay touches the GPU:
  1. rollout (CPU): closed loop in simulator processes, recording the MuJoCo state after every action;
     states and outcomes go to results/rs/video_rollouts/<name>.npz
  2. render (EGL): replay the states from an oblique free camera and encode H.264 clips into --out.

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m compgen.rs.video_policy rollout --workers 8
  MUJOCO_GL=egl python -m compgen.rs.video_policy render --out docs/static/videos
  MUJOCO_GL=egl python -m compgen.rs.video_policy sdp --out results/rs/videos_sdp   # SDP on the same scenes

Episodes are chosen as follows (also stated on the page): for each showcase combination, the first
evaluation scene (development scenes for pairs, frozen test scenes for triples) in which FactorDP
succeeds; Diffusion Policy is then run on that same scene with the same sampling seed. Success rates
over all scenes are in the paper; these clips illustrate behaviour, not rates.
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CKPT = os.path.join(ROOT, "results", "rs")
ROLL = os.path.join(ROOT, "results", "rs", "video_rollouts")
T_VIDEO = 600
HOLD = 25                       # actions kept after the first success
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
NAMES = {"O": "post", "L": "duct", "G": "gap", "I": "tilted peg", "Y": "keyed seat", "F": "force limit"}
VIEW = dict(lookat=(-0.08, 0.0, 0.92), distance=1.18, azimuth=235.0, elevation=-30.0)

SDP = "sdp_k0_s0"                # Sparse Diffusion Policy baseline (third column in cmp_sdp_*.mp4)
# scene seeds of the published cmp_<combo>.mp4 clips (recovered by matching their first frame), so SDP clips
# can be made on the same scenes without the FactorDP / DP rollouts:  python -m compgen.rs.video_policy sdp
CMP_SCENES = {"OL": 7007001, "LG": 7010000, "LY": 7011000, "GF": 7013000,
              "OLF": 9300000, "LGF": 10200003, "OLY": 9200001}
PAIRS = ["OL", "LG", "LY", "GF"]
TRIPLES = ["OLF", "LGF", "OLY"]


def label(combo):
    return " + ".join(NAMES[c] for c in combo) if combo and combo != "-" else "no constraint"


# ------------------------------------------------------------------ phase 1: rollouts (CPU)
def _worker(conn):
    os.environ["MUJOCO_GL"] = "egl"
    from .control import TaskController, from_rot6d
    from .env import CONTACT_EPS
    from .expert import make_env
    from .obs import scene_obs, step_obs
    env = make_env(has_offscreen_renderer=False)
    ctl = TaskController(env)
    base, t = None, 0
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            combo, seed = arg
            env.set_task("" if combo == "-" else combo, seed)
            env.reset()
            ctl.reset()
            base, t = scene_obs(env), 0
            conn.send((step_obs(env, base, t), [env.sim.get_state().flatten()]))
        elif cmd == "step":
            states, flags = [], []
            for a in arg:
                ctl.act(a[:3], from_rot6d(a[3:9]), a[9])
                t += 1
                states.append(env.sim.get_state().flatten())
                ev = env.evaluate()
                flags.append((ev["success"], ev["max_path_force"] >= CONTACT_EPS))
            conn.send((step_obs(env, base, t), states, flags))
        elif cmd == "eval":
            conn.send(env.evaluate())
        elif cmd == "close":
            return


class Sims:
    def __init__(self, n):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b,), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=30)


def _load(name):
    import torch
    from .policy import build_model
    from .train import ADIM_STEP, H, Normalizer
    ck = torch.load(os.path.join(CKPT, name + ".pt"), map_location="cpu")
    norm = Normalizer.from_state(ck["norm"], "cpu")
    model = build_model(ck["arch"], H * ADIM_STEP, H)
    model.load_state_dict(ck["model"])
    return model.eval(), norm


def rollout(sims, ckpt, episodes, masks=None, gen_seed=0, t_max=T_VIDEO):
    """episodes: list of (combo, scene seed); masks: per episode, the experts to sum (None: the active set).
    Returns per episode dict(states, success_t, contact_t, eval)."""
    import torch
    from ..models import DDPM
    from .obs import SLICE
    from .rules import SHORT
    from .train import ADIM_STEP, EXEC, H, model_inputs
    model, norm = _load(ckpt)
    ddpm = DDPM(device="cpu")
    n = len(sims.conns)
    out = []
    for b0 in range(0, len(episodes), n):
        batch = episodes[b0:b0 + n]
        bm = (masks or [None] * len(episodes))[b0:b0 + n]
        conns = sims.conns[:len(batch)]
        gen = torch.Generator().manual_seed(gen_seed)
        for c, ep in zip(conns, batch):
            c.send(("reset", ep))
        rep = [c.recv() for c in conns]
        obs = np.stack([r[0] for r in rep])
        rec = [dict(states=list(r[1]), success_t=None, contact_t=None) for r in rep]
        mvec = torch.tensor([[float(r in (m if m is not None else ep[0])) for r in SHORT]
                             for m, ep in zip(bm, batch)])
        for _ in range(0, t_max, EXEC):
            o = torch.tensor(obs)
            o[:, SLICE["mask"]] = torch.where(torch.tensor([m is None for m in bm])[:, None],
                                              o[:, SLICE["mask"]], mvec)
            with torch.no_grad():
                a = ddpm.sample(model, *model_inputs(norm, o), H * ADIM_STEP, gen=gen)
            a = norm.unact(a)[:, :EXEC].numpy()
            a[..., 9] = np.where(a[..., 9] > 0, 1.0, -1.0)
            for c, ai in zip(conns, a):
                c.send(("step", ai))
            rep = [c.recv() for c in conns]
            obs = np.stack([r[0] for r in rep])
            for r, (_, st, fl) in zip(rec, rep):
                for s, (ok, hit) in zip(st, fl):
                    r["states"].append(s)
                    k = len(r["states"]) - 1
                    if ok and r["success_t"] is None:
                        r["success_t"] = k
                    if hit and r["contact_t"] is None:
                        r["contact_t"] = k
            if all(r["success_t"] is not None and len(r["states"]) > r["success_t"] + HOLD for r in rec):
                break
        for r, c in zip(rec, conns):
            c.send(("eval", None))
            r["eval"] = c.recv()
            r["success"] = bool(r["eval"]["success"])
        out += rec
        print(f"  {ckpt}: {b0 + len(batch)}/{len(episodes)}", flush=True)
    return out


def save(name, ckpt, combo, seed, r, extra=None):
    os.makedirs(ROLL, exist_ok=True)
    meta = dict(name=name, ckpt=ckpt, combo=combo, seed=int(seed), success=bool(r["success"]),
                success_t=r["success_t"], contact_t=r["contact_t"], **(extra or {}))
    np.savez_compressed(os.path.join(ROLL, name + ".npz"), states=np.stack(r["states"]),
                        meta=json.dumps(meta))
    print(f"saved {name}: success={meta['success']} t={meta['success_t']} contact={meta['contact_t']}",
          flush=True)


def scenes(combo, n):
    """Evaluation scenes: development scenes (as in train.py) for pairs, frozen test scenes for 3+."""
    from .train import DATA, DEV_PAIRS, DEV_SEED, SINGLES, TRAIN_PAIRS
    if len(combo) >= 3:
        test = json.load(open(os.path.join(DATA, "testset.json")))
        return [(combo, s) for s in test[combo]["seeds"][:n]]
    combos = ["-"] + SINGLES + TRAIN_PAIRS + DEV_PAIRS
    return [(combo, DEV_SEED + 1000 * combos.index(combo) + i) for i in range(n)]


def find(sims, ckpt, eps, want=True):
    """Runs the scenes batch by batch until one ends with success == want; returns (record, episode)."""
    n = len(sims.conns)
    for b0 in range(0, len(eps), n):
        batch = eps[b0:b0 + n]
        for r, ep in zip(rollout(sims, ckpt, batch), batch):
            if r["success"] == want:
                return r, ep
    return None, None


def do_rollouts(workers, screen):
    sims = Sims(workers)
    fdp, dp = "factorized_unet_k0_s0", "dp_unet_k0_s0"
    done = lambda n: os.path.exists(os.path.join(ROLL, n + ".npz"))
    # FactorDP vs DP on unseen pairs and triples
    for combo in PAIRS + TRIPLES:
        if done(f"cmp_{combo}_dp"):
            continue
        r, ep = find(sims, fdp, scenes(combo, screen))
        if r is None:
            print(f"no FactorDP success on {combo} in {screen} scenes", flush=True)
            continue
        save(f"cmp_{combo}_factordp", fdp, *ep, r)
        save(f"cmp_{combo}_dp", dp, *ep, rollout(sims, dp, [ep])[0])
    # SDP on the same scenes and sampling seed as the FactorDP / DP comparison above
    for combo in PAIRS + TRIPLES:
        if done(f"cmp_{combo}_sdp") or not done(f"cmp_{combo}_factordp"):
            continue
        m = json.loads(str(np.load(os.path.join(ROLL, f"cmp_{combo}_factordp.npz"))["meta"]))
        ep = (m["combo"], m["seed"])
        save(f"cmp_{combo}_sdp", SDP, *ep, rollout(sims, SDP, [ep])[0])
    # which experts are summed, on the post + duct scene shown above
    if not done("experts_OL_OL"):
        m = json.loads(str(np.load(os.path.join(ROLL, "cmp_OL_factordp.npz"))["meta"]))
        ep = (m["combo"], m["seed"])
        masks = ["", "O", "L", "OL"]
        res = rollout(sims, fdp, [ep] * 4, masks=masks)
        for m, r in zip(masks, res):
            save(f"experts_OL_{m or 'base'}", fdp, *ep, r, dict(experts=m))
    # adding the keyed seat (H4): FactorDP + new expert vs fine-tuned DP, on an old skill and a new pair
    for combo in ["O", "LY"]:
        if done(f"add_{combo}_dp"):
            continue
        eps = scenes(combo, screen)
        r, ep = find(sims, "factorized_unet_addY_s0", eps)
        if r is None:
            ep = eps[0]
            r = rollout(sims, "factorized_unet_addY_s0", [ep])[0]
        save(f"add_{combo}_factordp", "factorized_unet_addY_s0", *ep, r)
        save(f"add_{combo}_dp", "dp_unet_addY_s0", *ep, rollout(sims, "dp_unet_addY_s0", [ep])[0])
    # failure cases: post + gap, tilted peg
    for combo in ["OG", "I"]:
        if done(f"fail_{combo}"):
            continue
        r, ep = find(sims, fdp, scenes(combo, min(screen, 8)), want=False)
        if r is not None:
            save(f"fail_{combo}", fdp, *ep, r)
    sims.close()


def do_sdp(workers, out):
    """SDP alone on the scenes of the published comparison clips: rollout, then render sdp_<combo>.mp4.
    Each clip is at least as long as the published cmp_<combo>.mp4, so the two can be put side by side."""
    sims = Sims(1)                    # one episode per batch: the same sampling noise as the DP column
    for combo, seed in CMP_SCENES.items():
        if not os.path.exists(os.path.join(ROLL, f"cmp_{combo}_sdp.npz")):
            save(f"cmp_{combo}_sdp", SDP, combo, seed, rollout(sims, SDP, [(combo, seed)])[0])
    sims.close()
    from .expert import make_env
    env = make_env(has_offscreen_renderer=True)
    for combo in CMP_SCENES:
        _, m = load_roll(f"cmp_{combo}_sdp")
        pub = os.path.join(ROOT, "docs", "static", "videos", f"cmp_{combo}.mp4")
        n_pub = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                    "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", pub],
                                   capture_output=True, text=True).stdout.strip() or 0) * 2
        n = max(n_pub, trim_len(m, n_max=T_VIDEO))
        kind = "unseen pair" if len(combo) == 2 else "unseen triple"
        c, _ = clip(env, f"cmp_{combo}_sdp", "Sparse Diffusion Policy", f"{label(combo)} · {kind}", 640, 480, n)
        encode(c, os.path.join(out, f"sdp_{combo}.mp4"))
        print(f"sdp_{combo}.mp4: success={m['success']} frames={len(c)} (published clip {n_pub // 2})",
              flush=True)


# ------------------------------------------------------------------ phase 2: render (EGL)
class Camera:
    def __init__(self, env, w, h):
        import mujoco
        self.env, self.mj = env, mujoco
        self.r = mujoco.Renderer(env.sim.model._model, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = VIEW["lookat"]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = VIEW["distance"], VIEW["azimuth"], VIEW["elevation"]
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[1] = 1

    def __call__(self):
        self.r.update_scene(self.env.sim.data._data, camera=self.cam, scene_option=self.opt)
        return self.r.render()

    def close(self):
        self.r.close()


def replay(env, combo, seed, states, w, h, stride=2):
    env.set_task("" if combo == "-" else combo, seed)
    env.reset()
    cam = Camera(env, w, h)
    frames = []
    for k in range(0, len(states), stride):
        env.sim.set_state_from_flattened(states[k])
        env.sim.forward()
        frames.append((k, cam()))
    cam.close()
    return frames


def overlay(img, title, sub=None, status=None):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    W = im.width
    s = W / 640
    fb, fr = ImageFont.truetype(FONT_B, int(19 * s)), ImageFont.truetype(FONT, int(15 * s))
    d.rectangle([0, 0, W, int((54 if sub else 34) * s)], fill=(10, 12, 14, 150))
    d.text((int(12 * s), int(7 * s)), title, font=fb, fill=(255, 255, 255, 255))
    if sub:
        d.text((int(12 * s), int(31 * s)), sub, font=fr, fill=(225, 228, 230, 255))
    if status:
        text, col = status
        tw = d.textlength(text, font=fb)
        x0, y0 = W - tw - int(30 * s), im.height - int(40 * s)
        d.rounded_rectangle([x0, y0, W - int(10 * s), im.height - int(10 * s)], radius=int(8 * s),
                            fill=col + (225,))
        d.text((x0 + int(10 * s), y0 + int(4 * s)), text, font=fb, fill=(255, 255, 255, 255))
    return np.asarray(im)


OK, BAD = (34, 139, 84), (196, 52, 52)


def status_at(meta, k, n=None):
    if meta["contact_t"] is not None and k >= meta["contact_t"]:
        return ("✗ collision", BAD)
    if meta["success_t"] is not None and k >= meta["success_t"]:
        return ("✓ seated", OK)
    if n is not None and not meta["success"] and k >= n - 40:      # episode ran out of time
        return ("✗ not seated", BAD)
    return None


def encode(frames, path, fps=20):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow",
                          "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                         stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    p.wait()
    # poster frame
    from PIL import Image
    Image.fromarray(frames[min(len(frames) - 1, int(len(frames) * 0.55))]).save(path[:-4] + ".jpg", quality=82)
    print("wrote", path, len(frames), "frames", flush=True)


def load_roll(name):
    z = np.load(os.path.join(ROLL, name + ".npz"))
    return z["states"], json.loads(str(z["meta"]))


def clip(env, name, title, sub, w, h, end=None):
    st, meta = load_roll(name)
    end = end or len(st)
    fr = replay(env, meta["combo"], meta["seed"], st[:end], w, h)
    # the time-out badge only where the clip shows the end of the episode
    n = min(end, len(st)) if end >= len(st) - 1 else None
    return [overlay(f, title, sub, status_at(meta, k, n)) for k, f in fr], meta


def trim_len(*metas, n_max):
    ends = [m["success_t"] + HOLD if m["success_t"] is not None else n_max for m in metas]
    return min(max(ends), n_max)


def pad(frames, n):
    return frames + [frames[-1]] * (n - len(frames))


def side_by_side(*cols, gap=6):
    n = max(len(c) for c in cols)
    cols = [pad(c, n) for c in cols]
    out = []
    for fs in zip(*cols):
        h = fs[0].shape[0]
        sep = np.full((h, gap, 3), 255, np.uint8)
        row = [fs[0]]
        for f in fs[1:]:
            row += [sep, f]
        out.append(np.concatenate(row, 1))
    return out


def grid(clips, ncol=2, gap=6):
    n = max(len(c) for c in clips)
    clips = [pad(c, n) for c in clips]
    rows = []
    for i in range(0, len(clips), ncol):
        rows.append(side_by_side(*clips[i:i + ncol], gap=gap))
    out = []
    for fs in zip(*rows):
        w = fs[0].shape[1]
        sep = np.full((gap, w, 3), 255, np.uint8)
        stack = [fs[0]]
        for f in fs[1:]:
            stack += [sep, f]
        out.append(np.concatenate(stack, 0))
    return out


def do_render(out, only=None):
    from .expert import make_env, run_expert
    env = make_env(has_offscreen_renderer=True)
    W, H = 640, 480
    want = lambda k: only is None or k in only
    have = lambda n: os.path.exists(os.path.join(ROLL, n + ".npz"))
    # FactorDP vs SDP vs DP, same scene and sampling seed
    for combo in PAIRS + TRIPLES:
        if not (want("cmp_sdp") and have(f"cmp_{combo}_sdp")):
            continue
        names = [f"cmp_{combo}_factordp", f"cmp_{combo}_sdp", f"cmp_{combo}_dp"]
        n = trim_len(*[load_roll(nm)[1] for nm in names], n_max=T_VIDEO)
        kind = "unseen pair" if len(combo) == 2 else "unseen triple"
        cols = [clip(env, nm, t, f"{label(combo)} · {kind}", W, H, n)[0]
                for nm, t in zip(names, ["FactorDP (ours)", "Sparse Diffusion Policy", "Diffusion Policy"])]
        encode(side_by_side(*cols), os.path.join(out, f"cmp_sdp_{combo}.mp4"))
    # comparisons
    for combo in PAIRS + TRIPLES:
        if not (want("cmp") and have(f"cmp_{combo}_dp")):
            continue
        _, mf = load_roll(f"cmp_{combo}_factordp")
        _, md = load_roll(f"cmp_{combo}_dp")
        n = trim_len(mf, md, n_max=T_VIDEO)
        kind = "unseen pair" if len(combo) == 2 else "unseen triple"
        a, _ = clip(env, f"cmp_{combo}_factordp", "FactorDP (ours)", f"{label(combo)} · {kind}", W, H, n)
        b, _ = clip(env, f"cmp_{combo}_dp", "Diffusion Policy", f"{label(combo)} · {kind}", W, H, n)
        encode(side_by_side(a, b), os.path.join(out, f"cmp_{combo}.mp4"))
    # hero: FactorDP alone on four unseen combinations
    if want("hero"):
        names = [n for n in ("cmp_OLF_factordp", "cmp_LGF_factordp", "cmp_OLY_factordp", "cmp_LY_factordp")
                 if have(n)]
        if names:
            cl = []
            for nm in names:
                _, m = load_roll(nm)
                n = trim_len(m, n_max=T_VIDEO)
                c, _ = clip(env, nm, label(m["combo"]), "unseen · trained on single constraints only", W, H, n)
                cl.append(c)
            encode(grid(cl, 2), os.path.join(out, "hero.mp4"))
    # experts: which experts are summed
    if want("experts") and have("experts_OL_OL"):
        cl = []
        titles = {"base": "base only", "O": "base + post expert", "L": "base + duct expert",
                  "OL": "base + post + duct experts"}
        metas = [load_roll(f"experts_OL_{m}")[1] for m in titles]
        n = trim_len(*metas, n_max=T_VIDEO)
        for m, t in titles.items():
            c, _ = clip(env, f"experts_OL_{m}", t, "post + duct scene", W, H, n)
            cl.append(c)
        encode(grid(cl, 2), os.path.join(out, "experts_OL.mp4"))
    # adding a constraint
    for combo in ["O", "LY"]:
        if not (want("add") and have(f"add_{combo}_dp")):
            continue
        _, mf = load_roll(f"add_{combo}_factordp")
        _, md = load_roll(f"add_{combo}_dp")
        n = trim_len(mf, md, n_max=T_VIDEO)
        what = "old skill" if len(combo) == 1 else "new pair"
        a, _ = clip(env, f"add_{combo}_factordp", "FactorDP + new keyed-seat expert", f"{label(combo)} · {what}",
                    W, H, n)
        b, _ = clip(env, f"add_{combo}_dp", "Diffusion Policy, fine-tuned", f"{label(combo)} · {what}", W, H, n)
        encode(side_by_side(a, b), os.path.join(out, f"add_{combo}.mp4"))
    # failures
    for combo in ["OG", "I"]:
        if want("fail") and have(f"fail_{combo}"):
            c, _ = clip(env, f"fail_{combo}", "FactorDP: failure case", label(combo), W, H)
            encode(c, os.path.join(out, f"fail_{combo}.mp4"))
    # scripted demonstrations of the single constraints (training data)
    if want("demos"):
        cl = []
        for combo in ["-"] + list("OLGIYF"):
            for seed in range(20):
                info, rec = run_expert(env, "" if combo == "-" else combo, seed)
                if info["success"]:
                    break
            fr = replay(env, combo, seed, rec.states, W, H)
            cl.append([overlay(f, label(combo).capitalize(), "scripted demonstration") for _, f in fr])
            encode(cl[-1], os.path.join(out, f"demo_{'none' if combo == '-' else combo}.mp4"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["rollout", "render", "sdp"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--screen", type=int, default=16, help="scenes tried per combination to find a success")
    p.add_argument("--out", default=os.path.join(ROOT, "docs", "static", "videos"))
    p.add_argument("--only", nargs="*")
    a = p.parse_args()
    if a.phase == "rollout":
        import torch
        torch.set_num_threads(4)
        do_rollouts(a.workers, a.screen)
    elif a.phase == "sdp":
        do_sdp(a.workers, a.out)
    else:
        do_render(a.out, a.only)


if __name__ == "__main__":
    sys.exit(main())
