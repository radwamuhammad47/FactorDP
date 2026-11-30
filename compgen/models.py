"""Three epsilon-prediction networks for a DDPM action-chunk policy. All take the
same inputs: noisy action chunk, diffusion timestep, base observation, and the
(params, mask) of the five constraints. They differ only in structure."""
import math
import torch
import torch.nn as nn

from .env import NC, PDIM

OBS_DIM = 6  # x, y, theta, t/T, gx, gy


def timestep_emb(t, dim=64):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ResMLP(nn.Module):
    def __init__(self, din, dout, width, depth):
        super().__init__()
        self.inp = nn.Linear(din, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dout))

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class MonoMLP(nn.Module):
    """Monolithic: one network sees every constraint slot (zeroed when inactive)."""

    def __init__(self, adim, width=512, depth=4, obs_dim=OBS_DIM, nc=NC, pdim=PDIM):
        super().__init__()
        self.net = ResMLP(adim + 64 + obs_dim + nc * (pdim + 1), adim, width, depth)

    def forward(self, a, t, obs, prm, mask):
        c = torch.cat([prm * mask[..., None], mask[..., None]], -1).flatten(1)
        return self.net(torch.cat([a, timestep_emb(t), obs, c], -1))


class MonoTransformer(nn.Module):
    """Monolithic but set-structured: active constraints are tokens that interact
    with the action token through self-attention."""

    def __init__(self, adim, d=192, layers=4, heads=4, obs_dim=OBS_DIM, nc=NC, pdim=PDIM):
        super().__init__()
        self.nc = nc
        self.a_in = nn.Linear(adim, d)
        self.t_in = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        self.o_in = nn.Linear(obs_dim, d)
        self.c_in = nn.ModuleList(nn.Linear(pdim, d) for _ in range(nc))
        self.c_type = nn.Parameter(torch.randn(nc, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, adim))

    def forward(self, a, t, obs, prm, mask):
        tok_a = self.a_in(a) + self.t_in(timestep_emb(t))
        tok_o = self.o_in(obs)
        tok_c = torch.stack([self.c_in[i](prm[:, i]) for i in range(self.nc)], 1) + self.c_type
        x = torch.cat([tok_a[:, None], tok_o[:, None], tok_c], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :2]), 1 - mask], 1).bool()
        return self.out(self.enc(x, src_key_padding_mask=pad)[:, 0])


class Factorized(nn.Module):
    """Sum of experts: eps = f_0(a, t, obs) + sum_i mask_i * f_i(a, t, obs, c_i).
    Each constraint head only ever sees its own parameters."""

    def __init__(self, adim, width=206, depth=4, obs_dim=OBS_DIM, nc=NC, pdim=PDIM):
        super().__init__()
        self.base = ResMLP(adim + 64 + obs_dim, adim, width, depth)
        self.heads = nn.ModuleList(ResMLP(adim + 64 + obs_dim + pdim, adim, width, depth) for _ in range(nc))

    def forward(self, a, t, obs, prm, mask):
        x = torch.cat([a, timestep_emb(t), obs], -1)
        eps = self.base(x)
        active = mask.bool()
        for i, h in enumerate(self.heads):
            idx = active[:, i].nonzero(as_tuple=True)[0]
            if idx.numel():
                eps = eps.index_add(0, idx, h(torch.cat([x[idx], prm[idx, i]], -1)))
        return eps


MODELS = {"mono_mlp": MonoMLP, "mono_tf": MonoTransformer, "factorized": Factorized}


class DDPM:
    def __init__(self, steps=100, device="cuda"):
        s = 0.008
        x = torch.linspace(0, steps, steps + 1, device=device)
        ac = torch.cos(((x / steps) + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        self.abar = ac[1:].clamp(1e-5, 1.0)
        self.steps = steps

    def loss(self, model, a0, obs, prm, mask):
        t = torch.randint(0, self.steps, (a0.shape[0],), device=a0.device)
        noise = torch.randn_like(a0)
        ab = self.abar[t][:, None]
        at = ab.sqrt() * a0 + (1 - ab).sqrt() * noise
        return ((model(at, t, obs, prm, mask) - noise) ** 2).mean()

    @torch.no_grad()
    def sample(self, model, obs, prm, mask, adim, n_steps=10, gen=None):
        x = torch.randn(obs.shape[0], adim, device=obs.device, generator=gen)
        ts = torch.linspace(self.steps - 1, 0, n_steps, device=obs.device).long()
        for k, t in enumerate(ts):
            ab = self.abar[t]
            eps = model(x, t.expand(x.shape[0]), obs, prm, mask)
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-4, 4)
            ab_prev = self.abar[ts[k + 1]] if k + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x
