"""Factorized policy with constraint-local observation spaces: the base expert sees
the full observation, but each constraint head sees only features of its own
constraint, expressed in that constraint's frame. A head is then invariant to
how other active constraints change the rest of the state (e.g. the yaw head
does not see the object height that the slide constraint changes)."""
import torch
import torch.nn as nn

from ..models import ResMLP, timestep_emb
from .env import CUP_DEPTH, NC

F_LOCAL = 16
POS_SCALE = 10.0


def _obj_yaw2(q):
    """cos/sin of twice the object yaw from a wxyz quaternion (yaw is defined mod pi)."""
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return torch.stack([torch.cos(2 * yaw), torch.sin(2 * yaw)], -1)


def base_features(o):
    """Progress-only features for the base expert: nothing that a constraint changes
    (height, yaw, tilt) is visible, since height/tilt are absolute actions and yaw is
    held by default."""
    tcp, grip, half, goal, t = o[:, 0:3], o[:, 8:9], o[:, 16:19], o[:, 19:21], o[:, 21:22]
    return torch.cat([POS_SCALE * (tcp[:, :2] - goal), POS_SCALE * half, grip, t], -1)


BASE_DIM = 7


def local_features(o, prm):
    """o: raw (unnormalised) observation (B, 22); prm (B, NC, PDIM). Returns (B, NC, F_LOCAL)."""
    tcp, c2y, s2y = o[:, 0:3], o[:, 3:4], o[:, 4:5]
    appr, grip, objrel, quat, half, goal, t = (o[:, 5:8], o[:, 8:9], o[:, 9:12], o[:, 12:16], o[:, 16:19],
                                               o[:, 19:21], o[:, 21:22])
    S = POS_SCALE
    pil, bar, gate = prm[:, 0, :2], prm[:, 1, :2], prm[:, 2, :2]
    axis, ytar = prm[:, 3, :3], prm[:, 4, :2]
    cup = torch.cat([goal, torch.full_like(goal[:, :1], 0.025)], -1)
    feats = [
        # O: keep-out pillar, horizontal geometry only
        [S * (tcp[:, :2] - pil), S * (goal - pil), S * half, c2y, s2y],
        # L: low bar spans x; along-path distance and height (the variable L constrains)
        [S * (tcp[:, 1:2] - bar[:, 1:2]), S * tcp[:, 2:3], S * (goal[:, 1:2] - bar[:, 1:2]), S * half],
        # G: doorway
        [S * (tcp[:, :2] - gate), S * tcp[:, 2:3], S * (goal - gate), S * half, c2y, s2y],
        # I: cup frame
        [S * (tcp - cup), axis, appr, S * objrel, S * half, grip],
        # Y: the object's own yaw (not the TCP's) against the target, plus timing
        [_obj_yaw2(quat), ytar, S * (tcp[:, :2] - goal), t],
        # S: only what sets the table-contact height, plus timing
        [S * objrel[:, 2:3], S * half[:, 2:3], grip, t],
    ]
    out = torch.zeros(o.shape[0], NC, F_LOCAL, device=o.device)
    for i, f in enumerate(feats):
        f = torch.cat(f, -1)
        out[:, i, :f.shape[1]] = f
    return out


# action dimensions each constraint acts on (per chunk step: x y z yaw tilt_x tilt_y grip)
ACT_SCOPE = {
    "O": [0, 1, 3],          # the 21 cm hand must turn to clear the pillar
    "L": [0, 1, 2],
    "G": [0, 1, 2, 3],       # stay below the wall tops and align the hand with the gap
    "I": [0, 1, 2, 3, 4, 5],
    "Y": [3],
    "S": [2],
}
SCOPE_ORDER = "OLGIYS"
STEP_DIM = 7


class FactorizedLocal(nn.Module):
    """Each head reads and writes only its constraint's action dimensions, so it is
    never fed the parts of the noisy action that another constraint moves."""

    def __init__(self, adim, obs_dim, nc, pdim, width=206, depth=4, scoped=True):
        super().__init__()
        H = adim // STEP_DIM
        self.base = ResMLP(adim + 64 + BASE_DIM, adim, width, depth)
        self.dims = []
        for k in SCOPE_ORDER[:nc]:
            sc = ACT_SCOPE[k] if scoped else list(range(STEP_DIM))
            self.register_buffer(f"dims_{k}", torch.tensor([h * STEP_DIM + d for h in range(H) for d in sc]))
            self.dims.append(f"dims_{k}")
        self.heads = nn.ModuleList(
            ResMLP(len(getattr(self, d)) + 64 + F_LOCAL, len(getattr(self, d)), width, depth) for d in self.dims)
        self.register_buffer("om", torch.zeros(obs_dim))
        self.register_buffer("os", torch.ones(obs_dim))

    def set_norm(self, om, os):
        self.om.copy_(om)
        self.os.copy_(os)

    def forward(self, a, t, obs, prm, mask):
        te = timestep_emb(t)
        raw = obs * self.os + self.om
        eps = self.base(torch.cat([a, te, base_features(raw)], -1))
        loc = local_features(raw, prm)
        active = mask.bool()
        for i, h in enumerate(self.heads):
            idx = active[:, i].nonzero(as_tuple=True)[0]
            if idx.numel():
                d = getattr(self, self.dims[i])
                out = torch.zeros(idx.numel(), eps.shape[1], device=eps.device, dtype=eps.dtype)
                out[:, d] = h(torch.cat([a[idx][:, d], te[idx], loc[idx, i]], -1))
                eps = eps.index_add(0, idx, out)
        return eps


class _RawObs(nn.Module):
    """Holds the observation normaliser so local_features can be computed from raw obs."""

    def __init__(self, obs_dim):
        super().__init__()
        self.register_buffer("om", torch.zeros(obs_dim))
        self.register_buffer("os", torch.ones(obs_dim))

    def set_norm(self, om, os):
        self.om.copy_(om)
        self.os.copy_(os)

    def constraint_inputs(self, obs, prm, mask):
        """(B, NC, PDIM + F_LOCAL): raw parameters plus the same constraint-local
        features FactorizedLocal's heads get, zeroed for inactive constraints."""
        loc = local_features(obs * self.os + self.om, prm)
        return torch.cat([prm, loc], -1) * mask[..., None]


class MonoLocalTransformer(_RawObs):
    """Control for FactorizedLocal: the monolithic transformer, with each constraint
    token fed the same constraint-local features (plus the raw parameters). Isolates
    the effect of the sum-of-experts structure from that of the features."""

    def __init__(self, adim, d=192, layers=4, heads=4, obs_dim=22, nc=NC, pdim=4):
        super().__init__(obs_dim)
        self.nc = nc
        self.a_in = nn.Linear(adim, d)
        self.t_in = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        self.o_in = nn.Linear(obs_dim, d)
        self.c_in = nn.ModuleList(nn.Linear(pdim + F_LOCAL, d) for _ in range(nc))
        self.c_type = nn.Parameter(torch.randn(nc, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, adim))

    def forward(self, a, t, obs, prm, mask):
        c = self.constraint_inputs(obs, prm, mask)
        tok_a = self.a_in(a) + self.t_in(timestep_emb(t))
        tok_o = self.o_in(obs)
        tok_c = torch.stack([self.c_in[i](c[:, i]) for i in range(self.nc)], 1) + self.c_type
        x = torch.cat([tok_a[:, None], tok_o[:, None], tok_c], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :2]), 1 - mask], 1).bool()
        return self.out(self.enc(x, src_key_padding_mask=pad)[:, 0])


class MonoLocalMLP(_RawObs):
    """Control for FactorizedLocal: one MLP over the observation and every
    constraint's local features (zeroed when inactive) plus the mask."""

    def __init__(self, adim, width=512, depth=4, obs_dim=22, nc=NC, pdim=4):
        super().__init__(obs_dim)
        self.net = ResMLP(adim + 64 + obs_dim + nc * (pdim + F_LOCAL + 1), adim, width, depth)

    def forward(self, a, t, obs, prm, mask):
        c = torch.cat([self.constraint_inputs(obs, prm, mask), mask[..., None]], -1).flatten(1)
        return self.net(torch.cat([a, timestep_emb(t), obs, c], -1))
