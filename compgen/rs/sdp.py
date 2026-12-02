"""Sparse Diffusion Policy (SDP) baseline for WorkcellAssembly.

SDP (Wang et al., CoRL 2024) is a transformer Diffusion Policy (DP-T) whose feed-forward layers are
mixture-of-experts (MoE) layers: a router picks the top-k of E shared experts for every action token, and
each task has its own router. A new task is learned by adding a router (and experts) while the old ones stay
frozen.

Adaptation to constraint combinations. In WorkcellAssembly a "task" is a constraint subset S, and the test
subsets are never seen in training, so a router per subset cannot be used. Instead there is one router for
the task (the base) and one per constraint, and the router logits of the active constraints are added:

    logits(x, S) = W_0 x + sum_{i in S} W_i x,         gate = softmax over the top-k logits

For a single constraint this is exactly a task-specific SDP router (W_0 + W_i); for an unseen S it is the
natural compositional extension, so SDP composes by *routing* where FactorDP composes by *summing outputs*.
Every expert and every router sees the full token (full observation), as in SDP.

  sdp         MoE transformer (E experts, top-k), ~12M parameters to match FactorDP
  dpt_dense   the same transformer with one dense FFN per layer: backbone control for SDP

Training adds a Switch-Transformer load-balancing loss (model.aux_loss, read by train.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import timestep_emb
from .obs import OBS_DIM
from .rules import NC

PDIM = 4


class MoEFFN(nn.Module):
    """Top-k mixture of E feed-forward experts with additive per-constraint routers."""

    def __init__(self, d, hidden, n_experts, top_k, nc=NC):
        super().__init__()
        self.E, self.k = n_experts, min(top_k, n_experts)
        self.w1 = nn.Parameter(torch.randn(n_experts, d, hidden) * d ** -0.5)
        self.b1 = nn.Parameter(torch.zeros(n_experts, hidden))
        self.w2 = nn.Parameter(torch.randn(n_experts, hidden, d) * hidden ** -0.5)
        self.b2 = nn.Parameter(torch.zeros(n_experts, d))
        # routers[0]: task (always on); routers[1 + i]: constraint i (on when i in S)
        self.routers = nn.ModuleList(nn.Linear(d, n_experts, bias=False) for _ in range(nc + 1))
        for r in self.routers:
            nn.init.normal_(r.weight, std=0.01)

    def forward(self, x, mask):
        B, T, d = x.shape
        flat = x.reshape(-1, d)
        on = torch.cat([torch.ones_like(mask[:, :1]), mask], 1)                     # (B, NC+1)
        logits = torch.stack([r(x) for r in self.routers], 2)                       # (B, T, NC+1, E)
        logits = (logits * on[:, None, :, None]).sum(2).reshape(-1, self.E)         # (B*T, E)
        if self.E == 1:
            h = F.gelu(flat @ self.w1[0] + self.b1[0]) @ self.w2[0] + self.b2[0]
            return h.view(B, T, d), flat.new_zeros(())
        top_v, top_i = logits.topk(self.k, -1)
        gate = top_v.softmax(-1)                                                    # (N, k)
        out = torch.zeros_like(flat)
        for e in range(self.E):
            sel = (top_i == e)
            rows = sel.any(-1).nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            g = (gate[rows] * sel[rows]).sum(-1, keepdim=True)
            h = F.gelu(flat[rows] @ self.w1[e] + self.b1[e]) @ self.w2[e] + self.b2[e]
            out.index_add_(0, rows, g * h)
        # Switch-Transformer load balancing: E * sum_e (fraction routed to e) * (mean router prob of e)
        prob = logits.softmax(-1)
        frac = F.one_hot(top_i[:, 0], self.E).float().mean(0)
        aux = self.E * (frac * prob.mean(0)).sum()
        return out.view(B, T, d), aux


class Block(nn.Module):
    """DP-T decoder block: causal self-attention over action tokens, cross-attention to the condition
    tokens, then the (MoE) feed-forward layer."""

    def __init__(self, d, heads, hidden, n_experts, top_k):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = MoEFFN(d, hidden, n_experts, top_k)

    def forward(self, x, cond, mask, causal):
        h = self.n1(x)
        x = x + self.sa(h, h, h, attn_mask=causal, need_weights=False)[0]
        h = self.n2(x)
        x = x + self.ca(h, cond, cond, need_weights=False)[0]
        f, aux = self.ffn(self.n3(x), mask)
        return x + f, aux


class SDP(nn.Module):
    """eps(a^k, k, o, S): action tokens attend to [timestep token, observation token]; the observation
    token carries the same information as Diffusion Policy's condition (normalised observation, the
    active rules' parameters and the mask)."""

    def __init__(self, adim, horizon, d=256, layers=6, heads=4, hidden=384, n_experts=8, top_k=2,
                 aux_coef=0.01):
        super().__init__()
        self.H, self.D, self.aux_coef = horizon, adim // horizon, aux_coef
        self.a_in = nn.Linear(self.D, d)
        self.pos = nn.Parameter(torch.randn(1, horizon, d) * 0.02)
        self.t_in = nn.Sequential(nn.Linear(64, d), nn.Mish(), nn.Linear(d, d))
        self.o_in = nn.Sequential(nn.Linear(OBS_DIM + NC * (PDIM + 1), d), nn.Mish(), nn.Linear(d, d))
        self.cond_pos = nn.Parameter(torch.randn(1, 2, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, heads, hidden, n_experts, top_k) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, self.D))
        self.register_buffer("causal", torch.triu(torch.ones(horizon, horizon, dtype=torch.bool), 1),
                             persistent=False)
        self.aux_loss = torch.zeros(())

    def forward(self, a, t, obs, prm, mask):
        c = torch.cat([obs, (prm * mask[..., None]).flatten(1), mask], -1)
        cond = torch.stack([self.t_in(timestep_emb(t)), self.o_in(c)], 1) + self.cond_pos
        x = self.a_in(a.view(-1, self.H, self.D)) + self.pos
        aux = 0.0
        for b in self.blocks:
            x, au = b(x, cond, mask, self.causal)
            aux = aux + au
        self.aux_loss = self.aux_coef * aux / len(self.blocks)
        return self.out(x).reshape(a.shape[0], -1)


def build_sdp(name, adim, horizon):
    if name == "sdp":
        return SDP(adim, horizon)
    if name == "dpt_dense":            # same backbone, dense FFN sized to the same total parameters
        return SDP(adim, horizon, hidden=8 * 384, n_experts=1, top_k=1, aux_coef=0.0)
    raise ValueError(name)
