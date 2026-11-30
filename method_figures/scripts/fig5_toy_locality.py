"""Fig. 5: composition and locality in a 2-D toy, with real trained diffusion models (CPU only).

Action a = (lateral offset x, height z) of a via-point. Unconstrained demonstrations p(a|0) pass low and
straight. A post at lateral position c_O forces a sideways detour; a duct of height c_L forces a high pass:
    p(a|o,{O}) ∝ p(a|0) s((|x - c_O| - 0.45)/tau),     p(a|o,{L}) ∝ p(a|0) s((z - c_L)/tau).
As in the real observation, a fixture's entries are zero when it is absent: o = (c_O m_O, c_L m_L, m).
Training data: no constraint, O alone, L alone (random c_O, c_L). Test: the unseen pair with both fixtures.

  one network, full obs.     eps(a, k, o)                                            ~ Diffusion Policy
  factorized, full obs.      eps_0(a,k) + m_O eps_O(a,k,o) + m_L eps_L(a,k,o)         ~ ablation
  factorized, local inputs   eps_0(a,k) + m_O eps_O(a,k,c_O) + m_L eps_L(a,k,c_L)     ~ FactorDP

Reports, over 3 training seeds, the fraction of samples on random unseen-pair scenes that satisfy both
constraints (|x - c_O| > 0.45 and z > c_L), against the true composed distribution.
  CUDA_VISIBLE_DEVICES= .venv_rs/bin/python method_figures/scripts/fig5_toy_locality.py
"""
import json
import math
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
import torch.nn as nn

from figstyle import COL, INK, MUTED, GRID, setup, save

torch.set_num_threads(4)
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data")
R, TAU, T = 0.45, 0.05, 100
CO_RANGE, CL_RANGE = (-0.5, 0.5), (-0.45, 0.15)


def base(n, g):
    return torch.stack([torch.randn(n, generator=g) * 0.55, torch.randn(n, generator=g) * 0.45 - 0.3], 1)


def f_O(a, cO):
    return torch.sigmoid(((a[:, 0] - cO).abs() - R) / TAU)


def f_L(a, cL):
    return torch.sigmoid((a[:, 1] - cL) / TAU)


def uni(n, rng, g):
    return torch.rand(n, generator=g) * (rng[1] - rng[0]) + rng[0]


def scenes(n, which, g, cO=None, cL=None):
    """Samples (a, cO, cL) from p(a|0) * factors; per-sample fixture parameters (rejection sampling)."""
    A, CO, CL = [], [], []
    got = 0
    while got < n:
        m = 8 * n
        a = base(m, g)
        co = uni(m, CO_RANGE, g) if cO is None else torch.full((m,), cO)
        cl = uni(m, CL_RANGE, g) if cL is None else torch.full((m,), cL)
        w = torch.ones(m)
        if "O" in which:
            w = w * f_O(a, co)
        if "L" in which:
            w = w * f_L(a, cl)
        k = torch.rand(m, generator=g) < w
        A.append(a[k]), CO.append(co[k]), CL.append(cl[k])
        got += int(k.sum())
    return torch.cat(A)[:n], torch.cat(CO)[:n], torch.cat(CL)[:n]


def ok(a, cO, cL):
    return (((a[:, 0] - cO).abs() > R) & (a[:, 1] > cL)).float()


# ---------------------------------------------------------------- diffusion (100-step cosine DDPM)
_t = torch.linspace(0, T, T + 1)
_ab = torch.cos(((_t / T) + 0.008) / 1.008 * math.pi / 2) ** 2
ABAR = (_ab / _ab[0])[1:].clamp(1e-5, 1)
ALPHA = torch.cat([ABAR[:1], ABAR[1:] / ABAR[:-1]]).clamp(1e-4, 1)
BETA = 1 - ALPHA


def temb(k):
    f = torch.exp(-math.log(1000) * torch.arange(16) / 16)
    x = k[:, None].float() * f[None]
    return torch.cat([x.sin(), x.cos()], -1)


class MLP(nn.Module):
    def __init__(self, cin, w):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 + 32 + cin, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
                                 nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2))

    def forward(self, a, k, c):
        return self.net(torch.cat([a, temb(k), c], -1))


class OneNet(nn.Module):              # o = (cO mO, cL mL, mO, mL)
    def __init__(self):
        super().__init__()
        self.e = MLP(4, 224)

    def forward(self, a, k, o):
        return self.e(a, k, o)


class FactFull(nn.Module):
    def __init__(self):
        super().__init__()
        self.e0, self.eO, self.eL = MLP(0, 128), MLP(4, 128), MLP(4, 128)

    def forward(self, a, k, o):
        z = o[:, :0]
        return self.e0(a, k, z) + o[:, 2:3] * self.eO(a, k, o) + o[:, 3:4] * self.eL(a, k, o)


class FactLocal(nn.Module):
    def __init__(self):
        super().__init__()
        self.e0, self.eO, self.eL = MLP(0, 128), MLP(1, 128), MLP(1, 128)

    def forward(self, a, k, o):
        z = o[:, :0]
        return self.e0(a, k, z) + o[:, 2:3] * self.eO(a, k, o[:, 0:1]) + o[:, 3:4] * self.eL(a, k, o[:, 1:2])


def obs(cO, cL, mO, mL):
    n = len(cO)
    mO, mL = torch.full((n,), float(mO)), torch.full((n,), float(mL))
    return torch.stack([cO * mO, cL * mL, mO, mL], 1)


def train(model, a0, o, steps, seed):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.randint(len(a0), (2048,))
        k = torch.randint(T, (2048,))
        eps = torch.randn(2048, 2)
        ab = ABAR[k][:, None]
        loss = ((model(ab.sqrt() * a0[i] + (1 - ab).sqrt() * eps, k, o[i]) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def sample(model, o, seed):
    g = torch.Generator().manual_seed(seed)
    n = len(o)
    x = torch.randn(n, 2, generator=g)
    for k in reversed(range(T)):
        e = model(x, torch.full((n,), k), o)
        x = (x - BETA[k] / (1 - ABAR[k]).sqrt() * e) / ALPHA[k].sqrt()
        if k:
            x = x + (BETA[k] * (1 - ABAR[k - 1]) / (1 - ABAR[k])).sqrt() * torch.randn(n, 2, generator=g)
    return x


MODELS = [("onenet", "one net, full obs.", OneNet), ("factfull", "sum, full obs.", FactFull),
          ("factlocal", "sum, local (FactorDP)", FactLocal)]
SHOW = (0.2, -0.15)                    # the test scene drawn in the figure: post at x=0.2, duct height -0.15


def main():
    os.makedirs(OUT, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    N = 8000
    a0, _, _ = scenes(N, "", g)
    aO, cO, _ = scenes(N, "O", g)
    aL, _, cL = scenes(N, "L", g)
    z = torch.zeros(N)
    A = torch.cat([a0, aO, aL])
    O = torch.cat([obs(z, z, 0, 0), obs(cO, z, 1, 0), obs(z, cL, 0, 1)])
    # test: unseen pair on random scenes, and the one scene that is drawn
    gt = torch.Generator().manual_seed(1)
    tO, tL = uni(4000, CO_RANGE, gt), uni(4000, CL_RANGE, gt)
    truth, tcO, tcL = scenes(4000, "OL", gt)
    sO, sL = torch.full((2000,), SHOW[0]), torch.full((2000,), SHOW[1])
    truth_show, _, _ = scenes(2000, "OL", gt, cO=SHOW[0], cL=SHOW[1])
    res = {"truth": ok(truth, tcO, tcL).mean().item()}
    draw = {"truth": truth_show.numpy()}
    for key, label, cls in MODELS:
        res[key] = []
        for seed in range(3):
            m = train(cls(), A, O, 12000, seed)
            x = sample(m, obs(tO, tL, 1, 1), 50 + seed)
            res[key].append(ok(x, tO, tL).mean().item())
            print(key, seed, "params", sum(p.numel() for p in m.parameters()), "both ok", round(res[key][-1], 3), flush=True)
            if seed == 0:
                draw[key] = sample(m, obs(sO, sL, 1, 1), 7).numpy()
                draw[key + "_singles"] = (sample(m, obs(sO, sL, 1, 0), 8).numpy(), sample(m, obs(sO, sL, 0, 1), 9).numpy())
    json.dump(res, open(os.path.join(OUT, "toy_locality.json"), "w"), indent=1)
    np.savez(os.path.join(OUT, "toy_locality_draw.npz"), **{k: v for k, v in draw.items() if not isinstance(v, tuple)})
    print("truth", res["truth"])
    plot(res, draw, (aO, cO), (aL, cL))


def plot(res, draw, dO, dL):
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.8), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.07))
    xl, zl = (-1.75, 1.75), (-1.55, 1.25)

    def scene(ax, cO=None, cL=None):
        if cO is not None:
            ax.axvspan(cO - R, cO + R, color=COL["O"], alpha=0.12, lw=0)
            ax.axvline(cO, color=COL["O"], lw=0.8)
        if cL is not None:
            ax.axhspan(zl[0], cL, color=COL["L"], alpha=0.10, lw=0)
            ax.axhline(cL, color=COL["L"], lw=0.8)

    def pts(ax, a, col, n=1400):
        a = np.asarray(a)[:n]
        ax.scatter(a[:, 0], a[:, 1], s=1.1, color=col, alpha=0.35, lw=0, rasterized=True)

    # (a) training data: one O scene and one L scene (samples nearest to fixed parameters)
    ax = axes[0]
    (aO, cO), (aL, cL) = dO, dL
    sel = (cO - 0.2).abs() < 0.06
    pts(ax, aO[sel].numpy(), COL["O"], 700)
    sel = (cL + 0.15).abs() < 0.04
    pts(ax, aL[sel].numpy(), COL["L"], 700)
    scene(ax, 0.2, -0.15)
    ax.set_title("(a) training data", loc="left")
    ax = axes[1]
    scene(ax, *SHOW)
    pts(ax, draw["truth"], INK)
    ax.set_title("(b) target, O+L", loc="left")
    ax.text(0.03, 0.97, f"both satisfied\n{res['truth']:.2f}", transform=ax.transAxes, ha="left", va="top",
            fontsize=6.5, color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.6))
    for ax, (key, label, _) in zip(axes[2:], MODELS):
        scene(ax, *SHOW)
        pts(ax, draw[key], INK)
        v = np.array(res[key])
        ax.set_title(f"({'cde'[MODELS.index((key, label, _))]}) {label}", loc="left")
        ax.text(0.03, 0.97, f"both satisfied\n{v.mean():.2f} $\\pm$ {v.std():.2f}", transform=ax.transAxes, ha="left",
                va="top", fontsize=6.5, color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.6))
    for ax in axes:
        ax.set_xlim(*xl)
        ax.set_ylim(*zl)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GRID)
        ax.set_xlabel("lateral offset $x$")
    axes[0].set_ylabel("height $z$")
    save(fig, "fig5_toy_locality")


def plot_only():
    g = torch.Generator().manual_seed(0)
    N = 8000
    scenes(N, "", g)
    aO, cO, _ = scenes(N, "O", g)
    aL, _, cL = scenes(N, "L", g)
    res = json.load(open(os.path.join(OUT, "toy_locality.json")))
    draw = dict(np.load(os.path.join(OUT, "toy_locality_draw.npz")))
    plot(res, draw, (aO, cO), (aL, cL))


if __name__ == "__main__":
    import sys
    plot_only() if "--plot" in sys.argv else main()
