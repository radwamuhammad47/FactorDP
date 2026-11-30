"""Fig. 5: the composition mechanism in a 2-D toy, with real trained diffusion models (CPU, ~minutes).

Action a = (lateral offset x, height z) of a via-point. Unconstrained demonstrations p(a|0) pass low and
straight; "post" demonstrations (O) detour sideways (|x| large), "duct" demonstrations (L) pass high (z large):
    p(a|O) ∝ p(a|0) s((|x|-0.6)/0.06),   p(a|L) ∝ p(a|0) s(z/0.06),   s = logistic.
Training data contain only 0, O and L. At test we sample the unseen pair {O, L}, whose true distribution is
p(a|0) s_O s_L (two modes: high and to either side).

  factorized : eps(a,k,S) = eps_0(a,k) + [O in S] eps_O(a,k) + [L in S] eps_L(a,k)   (FactorDP's structure)
  monolithic : eps(a,k,m) with the constraint mask m as an input (DP's structure), queried at m = (1, 1)

Both: 3-layer MLPs, DDPM with 100 cosine steps, ancestral sampling. Reports the fraction of samples that
satisfy both constraints (|x| > 0.6 and z > 0) over 3 training seeds.
  CUDA_VISIBLE_DEVICES= .venv_rs/bin/python method_figures/scripts/fig5_toy_composition.py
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
XO, ZL, TAU = 0.6, 0.0, 0.06
T = 100


def base_samples(n, g):
    x = torch.randn(n, generator=g) * 0.5
    z = torch.randn(n, generator=g) * 0.45 - 0.3
    return torch.stack([x, z], 1)


def s_O(a):
    return torch.sigmoid((a[:, 0].abs() - XO) / TAU)


def s_L(a):
    return torch.sigmoid((a[:, 1] - ZL) / TAU)


def sample_constrained(n, which, g):
    """Rejection sampling from p(a|0) * prod of the soft factors in `which`."""
    out = []
    while sum(len(o) for o in out) < n:
        a = base_samples(8 * n, g)
        w = torch.ones(len(a))
        if "O" in which:
            w = w * s_O(a)
        if "L" in which:
            w = w * s_L(a)
        keep = torch.rand(len(a), generator=g) < w
        out.append(a[keep])
    return torch.cat(out)[:n]


def satisfied(a):
    return ((a[:, 0].abs() > XO) & (a[:, 1] > ZL)).float().mean().item()


# ---------------------------------------------------------------- diffusion
s = 0.008
_t = torch.linspace(0, T, T + 1)
_ab = torch.cos(((_t / T) + s) / (1 + s) * math.pi / 2) ** 2
ABAR = (_ab / _ab[0])[1:].clamp(1e-5, 1)
ALPHA = torch.cat([ABAR[:1], ABAR[1:] / ABAR[:-1]]).clamp(1e-4, 1)
BETA = 1 - ALPHA


def temb(k):
    f = torch.exp(-math.log(1000) * torch.arange(16) / 16)
    x = k[:, None].float() * f[None]
    return torch.cat([x.sin(), x.cos()], -1)


class MLP(nn.Module):
    def __init__(self, cin, w=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cin + 32, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(),
                                 nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 2))

    def forward(self, a, k, c=None):
        x = [a, temb(k)] + ([c] if c is not None else [])
        return self.net(torch.cat(x, -1))


class Factorized(nn.Module):
    def __init__(self):
        super().__init__()
        self.e0, self.eO, self.eL = MLP(2), MLP(2), MLP(2)

    def forward(self, a, k, m):
        return self.e0(a, k) + m[:, :1] * self.eO(a, k) + m[:, 1:] * self.eL(a, k)


class Monolithic(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = MLP(4, w=192)           # a little wider: similar parameter count to the three experts

    def forward(self, a, k, m):
        return self.e(a, k, m)


def train(model, data, steps, seed):
    torch.manual_seed(seed)
    a0 = torch.cat([d for d, _ in data])
    m = torch.cat([torch.tensor(mm, dtype=torch.float32).expand(len(d), 2) for d, mm in data])
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.randint(len(a0), (2048,))
        k = torch.randint(T, (2048,))
        eps = torch.randn(2048, 2)
        ab = ABAR[k][:, None]
        loss = ((model(ab.sqrt() * a0[i] + (1 - ab).sqrt() * eps, k, m[i]) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return model.eval()


@torch.no_grad()
def sample(model, mask, n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)
    m = torch.tensor(mask, dtype=torch.float32).expand(n, 2)
    for k in reversed(range(T)):
        kk = torch.full((n,), k)
        e = model(x, kk, m)
        x = (x - BETA[k] / (1 - ABAR[k]).sqrt() * e) / ALPHA[k].sqrt()
        if k:
            var = BETA[k] * (1 - ABAR[k - 1]) / (1 - ABAR[k])
            x = x + var.sqrt() * torch.randn(n, 2, generator=g)
    return x


def main():
    os.makedirs(OUT, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    N = 6000
    data = [(base_samples(N, g), (0, 0)), (sample_constrained(N, "O", g), (1, 0)), (sample_constrained(N, "L", g), (0, 1))]
    truth = sample_constrained(3000, "OL", g)
    res = {"factorized": [], "monolithic": [], "truth": satisfied(truth),
           "data": {"0": satisfied(data[0][0]), "O": satisfied(data[1][0]), "L": satisfied(data[2][0])}}
    keep = {}
    for seed in range(3):
        for name, cls in (("factorized", Factorized), ("monolithic", Monolithic)):
            model = train(cls(), data, 12000, seed)
            x = sample(model, (1, 1), 3000, 100 + seed)
            res[name].append(satisfied(x))
            print(name, seed, "params", sum(p.numel() for p in model.parameters()), "both satisfied", res[name][-1], flush=True)
            if seed == 0:
                keep[name] = x.numpy()
                keep[name + "_model"] = model
    json.dump(res, open(os.path.join(OUT, "toy_composition.json"), "w"), indent=1)

    # ------------------------------------------------------------ figure
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.75), sharex=True, sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    lim = (-1.7, 1.7), (-1.6, 1.3)
    gx, gz = np.meshgrid(np.linspace(*lim[0], 15), np.linspace(*lim[1], 13))
    grid = torch.tensor(np.stack([gx.ravel(), gz.ravel()], 1), dtype=torch.float32)

    def regions(ax, o=True, l=True):
        if o:
            ax.axvspan(-XO, XO, color=COL["O"], alpha=0.10, lw=0)
            ax.text(0, lim[1][0] + 0.08, "post", ha="center", va="bottom", fontsize=6, color=MUTED)
        if l:
            ax.axhspan(lim[1][0], ZL, color=COL["L"], alpha=0.08, lw=0)
            ax.text(lim[0][1] - 0.06, ZL - 0.06, "duct", ha="right", va="top", fontsize=6, color=MUTED)

    def pts(ax, a, col):
        a = np.asarray(a)[:1500]
        ax.scatter(a[:, 0], a[:, 1], s=1.2, color=col, alpha=0.35, lw=0, rasterized=True)

    fm = keep["factorized_model"]
    k_vis = torch.full((len(grid),), 8)           # a low noise level for the correction field
    with torch.no_grad():
        fO, fL = -fm.eO(grid, k_vis).numpy(), -fm.eL(grid, k_vis).numpy()

    ax = axes[0]
    regions(ax)
    pts(ax, data[0][0], COL["base"])
    ax.set_title("(a) unconstrained data $p(\\mathbf{a}\\mid\\emptyset)$", loc="left")
    ax = axes[1]
    regions(ax, l=False)
    pts(ax, data[1][0], COL["O"])
    ax.quiver(gx, gz, fO[:, 0], fO[:, 1], color=INK, alpha=0.55, width=0.006, scale=28, headwidth=3.5)
    ax.set_title("(b) O data, $-\\epsilon_{\\mathrm{O}}$ field", loc="left")
    ax = axes[2]
    regions(ax, o=False)
    pts(ax, data[2][0], COL["L"])
    ax.quiver(gx, gz, fL[:, 0], fL[:, 1], color=INK, alpha=0.55, width=0.006, scale=28, headwidth=3.5)
    ax.set_title("(c) L data, $-\\epsilon_{\\mathrm{L}}$ field", loc="left")
    for ax, name, title in ((axes[3], "factorized", "(d) sum of experts, O+L"),
                            (axes[4], "monolithic", "(e) one network, mask (1,1)")):
        regions(ax)
        pts(ax, keep[name], INK)
        v = np.array(res[name])
        ax.set_title(title, loc="left")
        ax.text(0.03, 0.97, f"both satisfied\n{v.mean():.2f} $\\pm$ {v.std():.2f}", transform=ax.transAxes,
                ha="left", va="top", fontsize=6.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, lw=0.6))
    for ax in axes:
        ax.set_xlim(*lim[0])
        ax.set_ylim(*lim[1])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GRID)
    axes[0].set_ylabel("height $z$")
    for ax in axes:
        ax.set_xlabel("lateral offset $x$")
    save(fig, "fig5_toy_composition")
    print("truth both-satisfied", res["truth"], "data", res["data"])


if __name__ == "__main__":
    main()
