"""Diffusion Policy's ConditionalUnet1D (Chi et al., 2023), compact re-implementation:
1D temporal convolutions over the action chunk with FiLM conditioning on the
diffusion step, observation and the (masked) constraint vector."""
import torch
import torch.nn as nn

from ..models import timestep_emb


class Conv1dBlock(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(8, cout), nn.Mish())

    def forward(self, x):
        return self.net(x)


class CondResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim, k=5):
        super().__init__()
        self.b1, self.b2 = Conv1dBlock(cin, cout, k), Conv1dBlock(cout, cout, k)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * cout))
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.b1(x)
        scale, bias = self.film(c)[..., None].chunk(2, 1)
        h = self.b2(scale * h + bias)
        return h + self.res(x)


class DPUNet(nn.Module):
    def __init__(self, adim, horizon, obs_dim, nc, pdim, down_dims=(48, 96, 192)):
        super().__init__()
        self.H, self.D = horizon, adim // horizon
        cond = 128 + obs_dim + nc * (pdim + 1)
        self.t_mlp = nn.Sequential(nn.Linear(64, 256), nn.Mish(), nn.Linear(256, 128))
        dims = [self.D] + list(down_dims)
        self.down = nn.ModuleList()
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            last = i == len(down_dims) - 1
            self.down.append(nn.ModuleList([CondResBlock(a, b, cond), CondResBlock(b, b, cond),
                                            nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity()]))
        mid = down_dims[-1]
        self.mid = nn.ModuleList([CondResBlock(mid, mid, cond), CondResBlock(mid, mid, cond)])
        self.up = nn.ModuleList()
        for i, (a, b) in enumerate(zip(reversed(dims[2:]), reversed(dims[1:-1]))):
            self.up.append(nn.ModuleList([CondResBlock(a * 2, b, cond), CondResBlock(b, b, cond),
                                          nn.ConvTranspose1d(b, b, 4, 2, 1)]))
        self.final = nn.Sequential(Conv1dBlock(down_dims[0], down_dims[0], 5), nn.Conv1d(down_dims[0], self.D, 1))

    def forward(self, a, t, obs, prm, mask):
        c = torch.cat([self.t_mlp(timestep_emb(t)), obs, (prm * mask[..., None]).flatten(1), mask], -1)
        x = a.view(-1, self.H, self.D).transpose(1, 2)
        skips = []
        for r1, r2, ds in self.down:
            x = r2(r1(x, c), c)
            skips.append(x)
            x = ds(x)
        for r in self.mid:
            x = r(x, c)
        for r1, r2, us in self.up:
            x = torch.cat([x, skips.pop()], 1)
            x = us(r2(r1(x, c), c))
        return self.final(x).transpose(1, 2).reshape(a.shape[0], -1)
