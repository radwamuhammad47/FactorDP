"""Compose, then correct: the scoped constraint-local experts (trained on single
constraints, frozen) plus a learned interaction term that is active only when two
or more constraints are on, trained on pair demonstrations.

  pair: g = sum over active pairs (i, j) of h(a, t, base, phi(i) + phi(j))
        one shared network for every pair, so a triple is corrected by the sum
        of its pairwise terms and an unseen pair reuses what h learned elsewhere.
  set:  g = transformer over the action token and the active constraints' tokens.

Both read only constraint-local features, and start at zero (output layer zeroed),
so before training the model is exactly the zero-shot composition.
"""
from itertools import combinations

import torch
import torch.nn as nn

from ..models import ResMLP, timestep_emb
from .local import BASE_DIM, F_LOCAL, FactorizedLocal, base_features, local_features

D_TOK = 128


class FactorizedInteract(nn.Module):
    def __init__(self, adim, obs_dim, nc, pdim, mode="pair", width=256, depth=3):
        super().__init__()
        self.mode, self.nc = mode, nc
        self.experts = FactorizedLocal(adim, obs_dim, nc, pdim)
        self.type_emb = nn.Parameter(torch.randn(nc, 32) * 0.02)
        self.phi = nn.Sequential(nn.Linear(F_LOCAL + 32, D_TOK), nn.GELU(), nn.Linear(D_TOK, D_TOK))
        if mode == "pair":
            self.g = ResMLP(adim + 64 + BASE_DIM + D_TOK, adim, width, depth)
            last = self.g.out[-1]
            self.pairs = torch.tensor(list(combinations(range(nc), 2)))
        else:
            self.a_in = nn.Linear(adim + 64 + BASE_DIM, D_TOK)
            layer = nn.TransformerEncoderLayer(D_TOK, 4, 4 * D_TOK, dropout=0.0, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, 3)
            self.g_out = nn.Sequential(nn.LayerNorm(D_TOK), nn.Linear(D_TOK, adim))
            last = self.g_out[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def set_norm(self, om, os):
        self.experts.set_norm(om, os)

    def interaction_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("experts.")]

    def forward(self, a, t, obs, prm, mask):
        eps = self.experts(a, t, obs, prm, mask)
        multi = (mask.sum(1) >= 2).nonzero(as_tuple=True)[0]
        if multi.numel() == 0:
            return eps
        raw = obs[multi] * self.experts.os + self.experts.om
        te = timestep_emb(t[multi])
        ctx = torch.cat([a[multi], te, base_features(raw)], -1)
        loc = local_features(raw, prm[multi])                                   # (B, NC, F)
        tok = self.phi(torch.cat([loc, self.type_emb.expand(len(multi), -1, -1)], -1))
        m = mask[multi].bool()
        if self.mode == "pair":
            pi, pj = self.pairs[:, 0].to(a.device), self.pairs[:, 1].to(a.device)
            b, k = (m[:, pi] & m[:, pj]).nonzero(as_tuple=True)                 # active (row, pair)
            z = tok[b, pi[k]] + tok[b, pj[k]]
            corr = torch.zeros_like(ctx[:, :a.shape[1]]).index_add(0, b, self.g(torch.cat([ctx[b], z], -1)))
        else:
            x = torch.cat([self.a_in(ctx)[:, None], tok], 1)
            pad = torch.cat([torch.zeros_like(m[:, :1]), ~m], 1)
            corr = self.g_out(self.enc(x, src_key_padding_mask=pad)[:, 0])
        return eps.index_add(0, multi, corr)
