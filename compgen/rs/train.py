"""Train a diffusion policy on WorkcellAssembly demonstrations and evaluate it
closed-loop in parallel simulator processes.

Actions are chunks of H absolute tool poses (position, rot6d) plus the gripper
command, executed through the differential-IK controller (compgen.rs.control);
EXEC of them are executed before replanning. Pose estimates of the nut, peg and fixtures are
perturbed during training (pose-estimation noise).

  python -m compgen.rs.train --model factorized_local --split k9 --seed 0
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

from ..models import DDPM
from .obs import OBS_DIM, SLICE
from .policy import build_model, rule_params

H, EXEC, ADIM_STEP = 16, 8, 10
T_MAX = 420
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(ROOT, "data", "rs")
RESULTS = os.path.join(ROOT, "results", "rs")
SINGLES = list("OLGIYF")
TRAIN_PAIRS = ["OL", "OI", "OF", "LG", "LY", "GI", "GF", "IY", "YF"]       # every rule appears in three
DEV_PAIRS = ["OG", "OY", "LI", "LF", "GY", "IF"]
SPLITS = {"k0": ["-"] + SINGLES, "k9": ["-"] + SINGLES + TRAIN_PAIRS}
POS_NOISE, ROT_NOISE = 0.001, np.deg2rad(1.0)     # 3 mm blurred the insertion aim past the 1.75 mm clearance
TOOL_NOISE = (0.005, np.deg2rad(2.0))
DEV_SEED = 7_000_000


# ------------------------------------------------------------------ data
def load_split(combos, device):
    obs, act = [], []
    for c in combos:
        d = np.load(os.path.join(DATA, f"{c}.npz"))
        o, a, L = d["obs"], d["actions"], d["lengths"]
        n, T = a.shape[:2]
        a = np.concatenate([a, np.repeat(a[:, -1:], H, 1)], 1)
        for i in range(n):
            for t in range(L[i]):
                obs.append(o[i, t])
                act.append(a[i, t:t + H].ravel())
    return torch.tensor(np.array(obs), device=device), torch.tensor(np.array(act), device=device)


def _small_rot(n, device, sigma):
    w = torch.randn(n, 3, device=device) * sigma
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    k = w / th
    K = torch.zeros(n, 3, 3, device=device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    I = torch.eye(3, device=device).expand(n, 3, 3)
    s, c = th.sin()[..., None], th.cos()[..., None]
    return I + s * K + (1 - c) * K @ K


def perceive(o):
    """Pose-estimation noise on the nut, the peg and the fixtures (raw observation, in place)."""
    n, dev = o.shape[0], o.device
    for k in ("nut_p", "peg_p"):
        o[:, SLICE[k]] += torch.randn(n, 3, device=dev) * POS_NOISE
    for k in ("nut_r", "peg_r"):
        R = _small_rot(n, dev, ROT_NOISE)
        r6 = o[:, SLICE[k]].view(n, 2, 3)
        o[:, SLICE[k]] = torch.einsum("bij,bkj->bki", R, r6).reshape(n, 6)
    for k, m in (("post", 2), ("duct", 1), ("gap", 2)):
        sl = SLICE[k]
        on = (o[:, sl].abs().sum(-1, keepdim=True) > 0).float()
        o[:, sl.start:sl.start + m] += torch.randn(n, m, device=dev) * POS_NOISE * on
    return o


class Normalizer:
    def __init__(self, obs, act):
        self.om, self.os = obs.mean(0), obs.std(0).clamp(min=1e-3)
        a = act.view(act.shape[0], H, ADIM_STEP)
        self.am, self.as_ = a.mean((0, 1)), a.std((0, 1)).clamp(min=1e-3)

    def obs(self, o):
        return (o - self.om) / self.os

    def act(self, a):
        return ((a.view(-1, H, ADIM_STEP) - self.am) / self.as_).flatten(1)

    def unact(self, a):
        return a.view(-1, H, ADIM_STEP) * self.as_ + self.am

    def state(self):
        return {k: v.cpu() for k, v in vars(self).items()}

    @classmethod
    def from_state(cls, st, device):
        n = cls.__new__(cls)
        for k, v in st.items():
            setattr(n, k, v.to(device))
        return n


def proprio_noise(o):
    """Training-time noise on the tool pose (in place): with exact proprioception a policy can predict the
    next target by continuing its own motion (copycat) instead of localising the handle and the peg."""
    n, dev = o.shape[0], o.device
    o[:, SLICE["tool_p"]] += torch.randn(n, 3, device=dev) * TOOL_NOISE[0]
    R = _small_rot(n, dev, TOOL_NOISE[1])
    o[:, SLICE["tool_r"]] = torch.einsum("bij,bkj->bki", R, o[:, SLICE["tool_r"]].view(n, 2, 3)).reshape(n, 6)
    return o


def model_inputs(norm, o):
    """Raw observations -> (normalised obs, rule params, mask). Hidden from every model: the episode
    clock (a policy slower than the expert would be misled by it) and the joint angles (the task-space
    controller makes them unnecessary, and they let a policy copy its own past motion)."""
    o = o.clone()
    o[:, SLICE["t"]] = 0
    o[:, SLICE["q"]] = 0
    return norm.obs(o), rule_params(o), o[:, SLICE["mask"]]


# ------------------------------------------------------------------ evaluation
def _env_worker(conn, render=False):
    """Simulator process. With render, every observation is (obs, camera images) as in compgen.rs.vla_data."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from .control import TaskController, from_rot6d
    from .expert import make_env
    from .obs import scene_obs, step_obs
    env = make_env(has_offscreen_renderer=render)
    ctl = TaskController(env)
    base, t = None, 0
    if render:
        from .vla_data import render as cams
        reply = lambda o: (o, cams(env))
    else:
        reply = lambda o: o
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            combo, seed = arg
            env.set_task("" if combo == "-" else combo, seed)
            env.reset()
            ctl.reset()
            base, t = scene_obs(env), 0
            conn.send(reply(step_obs(env, base, t)))
        elif cmd == "step":
            for a in arg:
                ctl.act(a[:3], from_rot6d(a[3:9]), a[9])
                t += 1
            conn.send(reply(step_obs(env, base, t)))
        elif cmd == "eval":
            conn.send(env.evaluate())
        elif cmd == "close":
            return


class VecEval:
    """n simulator processes. executable: the Python that runs them (the SmolVLA baseline runs in an
    environment without robosuite); render: they also return camera images."""

    def __init__(self, n, render=False, executable=None):
        self.n, self.render, self.executable = n, render, executable
        self._spawn()

    def _spawn(self):
        ctx = mp.get_context("spawn")
        main, hidden, path = sys.modules["__main__"], {}, list(sys.path)
        if self.executable:
            ctx.set_executable(self.executable)
            # the children get the parent's sys.path; give them the simulator environment's own
            import subprocess
            child = subprocess.run([self.executable, "-c", "import sys; print(repr(sys.path))"], capture_output=True,
                                   text=True, check=True).stdout
            sys.path[:] = [ROOT] + [q for q in eval(child) if q]
            # spawn re-imports the parent's main module in the child; that module may need packages the
            # simulator environment does not have, so the children are started without it
            for k in ("__spec__", "__file__"):
                if hasattr(main, k):
                    hidden[k] = getattr(main, k)
            main.__spec__ = None
            main.__dict__.pop("__file__", None)
        self.conns, self.procs = [], []
        try:
            for _ in range(self.n):
                a, b = ctx.Pipe()
                p = ctx.Process(target=_env_worker, args=(b, self.render), daemon=True)
                p.start()
                self.conns.append(a)
                self.procs.append(p)
        finally:
            sys.path[:] = path
            for k, v in hidden.items():
                setattr(main, k, v)

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(timeout=30)

    def run_fn(self, act_fn, episodes, t_max=T_MAX, recycle=True):
        """Closed loop with any policy: act_fn(obs (B, OBS_DIM), images or None, combos) -> (B, EXEC, 10)
        actions. Rendering simulators leak memory over resets, so with recycle they are restarted after
        every batch of episodes."""
        out = [None] * len(episodes)
        for b0 in range(0, len(episodes), self.n):
            if b0 and recycle and self.render:
                self.close()
                self._spawn()
            batch = episodes[b0:b0 + self.n]
            conns = self.conns[:len(batch)]
            for c, ep in zip(conns, batch):
                c.send(("reset", ep))
            rep = [c.recv() for c in conns]
            for _ in range(0, t_max, EXEC):
                if self.render:
                    obs, imgs = np.stack([r[0] for r in rep]), np.stack([r[1] for r in rep])
                else:
                    obs, imgs = np.stack(rep), None
                a = act_fn(obs, imgs, [ep[0] for ep in batch])
                for c, ai in zip(conns, a):
                    c.send(("step", ai))
                rep = [c.recv() for c in conns]
            for i, c in enumerate(conns):
                c.send(("eval", None))
                out[b0 + i] = c.recv()
        return out

    @torch.no_grad()
    def run(self, model, ddpm, norm, episodes, device, gen_seed=0, t_max=T_MAX):
        """episodes: list of (combo, seed). Returns a list of env.evaluate() dicts in the same order."""
        out = [None] * len(episodes)
        n = len(self.conns)
        gen = torch.Generator(device=device).manual_seed(gen_seed)
        for b0 in range(0, len(episodes), n):
            batch = episodes[b0:b0 + n]
            conns = self.conns[:len(batch)]
            for c, ep in zip(conns, batch):
                c.send(("reset", ep))
            obs = np.stack([c.recv() for c in conns])
            for _ in range(0, t_max, EXEC):
                o = torch.tensor(obs, device=device)
                a = ddpm.sample(model, *model_inputs(norm, o), H * ADIM_STEP, gen=gen)
                a = norm.unact(a)[:, :EXEC].cpu().numpy()
                a[..., 9] = np.where(a[..., 9] > 0, 1.0, -1.0)
                for c, ai in zip(conns, a):
                    c.send(("step", ai))
                obs = np.stack([c.recv() for c in conns])
            for i, c in enumerate(conns):
                c.send(("eval", None))
                out[b0 + i] = c.recv()
        return out


def summarize(results):
    keys = ("success", "seated", "pass_contact", "pass_Y", "pass_F")
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


def evaluate(model, ddpm, norm, vec, combos, n_eps, seed0, device):
    eps = [(c, seed0 + 1000 * ci + i) for ci, c in enumerate(combos) for i in range(n_eps)]
    res = vec.run(model, ddpm, norm, eps, device)
    out = {}
    for ci, c in enumerate(combos):
        out[c] = summarize(res[ci * n_eps:(ci + 1) * n_eps])
        print(f"  eval {c:6s} success {out[c]['success']:.3f}  seated {out[c]['seated']:.3f}", flush=True)
    return out


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="factorized_local")
    p.add_argument("--split", default="k0", choices=list(SPLITS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--eval_eps", type=int, default=24)
    p.add_argument("--eval", nargs="*", default=None, help="combos for the dev evaluation after training")
    p.add_argument("--train_combos", nargs="*", default=None, help="override the split's training combos")
    p.add_argument("--init", default=None, help="checkpoint to start from (its normaliser is kept)")
    p.add_argument("--train_only", nargs="*", default=None,
                   help="parameter-name prefixes to train (e.g. heads.4); every other parameter is frozen")
    p.add_argument("--tag", default=None, help="output name (default <model>_<split>_s<seed>)")
    a = p.parse_args()
    device = "cuda"
    torch.manual_seed(a.seed)
    train_combos = a.train_combos or SPLITS[a.split]
    obs, act = load_split(train_combos, device)
    print(f"{len(obs)} samples from {train_combos}", flush=True)
    init = torch.load(a.init, map_location=device) if a.init else None
    norm = Normalizer.from_state(init["norm"], device) if init else Normalizer(obs, act)
    if init:
        # obs dims that were constant in the init data (std at the clamp, e.g. an unseen rule's features and
        # mask bit) get unit std: old data still maps to 0 there, new data enters at O(1) instead of ~1000 sigma
        norm.os = torch.where(norm.os <= 1e-3, torch.ones_like(norm.os), norm.os)
    act_n = norm.act(act)
    adim = H * ADIM_STEP
    model, ema = build_model(a.model, adim, H).to(device), build_model(a.model, adim, H).to(device)
    if init:
        model.load_state_dict(init["model"])
    for m in (model, ema):          # after loading: the checkpoint's own normaliser buffers must not win
        if hasattr(m, "set_norm"):
            m.set_norm(norm.om, norm.os)
    ema.load_state_dict(model.state_dict())
    if a.train_only is not None:
        for name, q in model.named_parameters():
            q.requires_grad_(any(name.startswith(pre + ".") for pre in a.train_only))
    params = [q for q in model.parameters() if q.requires_grad]
    print(f"training {sum(q.numel() for q in params) / 1e6:.2f}M of "
          f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f}M parameters", flush=True)
    n_params = sum(q.numel() for q in model.parameters())
    ddpm = DDPM(device=device)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    t0 = time.time()
    for step in range(a.steps):
        idx = torch.randint(0, obs.shape[0], (a.batch,), device=device)
        o = proprio_noise(perceive(obs[idx].clone()))
        loss = ddpm.loss(model, act_n[idx], *model_inputs(norm, o))
        if hasattr(model, "aux_loss"):          # SDP: MoE load-balancing loss of this forward pass
            loss = loss + model.aux_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - 0.999)
        if step % 5000 == 0:
            print(f"[{a.tag or a.model} {a.split} s{a.seed}] step {step} loss {loss.item():.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
    ema.eval()
    os.makedirs(RESULTS, exist_ok=True)
    tag = a.tag or f"{a.model}_{a.split}_s{a.seed}"
    torch.save({"model": ema.state_dict(), "norm": norm.state(), "arch": a.model, "n_params": n_params},
               os.path.join(RESULTS, tag + ".pt"))
    del obs, act, act_n, opt
    torch.cuda.empty_cache()
    combos = a.eval if a.eval is not None else ["-"] + SINGLES + TRAIN_PAIRS + DEV_PAIRS
    vec = VecEval(a.workers)
    res = evaluate(ema, ddpm, norm, vec, combos, a.eval_eps, DEV_SEED, device)
    vec.close()
    json.dump({"model": a.model, "split": a.split, "seed": a.seed, "n_params": n_params, "init": a.init,
               "train_only": a.train_only, "train_combos": train_combos,
               "train_time_s": time.time() - t0, "results": res}, open(os.path.join(RESULTS, tag + ".json"), "w"),
              indent=1)
    mean = lambda cs: np.mean([res[c]["success"] for c in cs if c in res])
    print(f"DONE {tag} singles={mean(SINGLES):.3f} train_pairs={mean(TRAIN_PAIRS):.3f} "
          f"dev_pairs={mean(DEV_PAIRS):.3f}", flush=True)


if __name__ == "__main__":
    main()
