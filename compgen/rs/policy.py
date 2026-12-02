"""Policy networks for WorkcellAssembly (compgen.rs). Every model is an
epsilon-prediction network for a DDPM over action chunks and takes
(noisy chunk, diffusion step, normalised observation, rule parameters, rule mask).

  mono_tf          monolithic transformer: one token per rule with its raw parameters
  mono_local_tf    the same, each rule token fed its rule-local features
  dp_unet          Diffusion Policy's conditional 1-D UNet on the full observation
  factorized_local ours (MLP experts): a progress-only base expert plus one expert per rule
                   that reads only that rule's local features; their outputs are summed
  dp_unet_local    Diffusion Policy's UNet whose condition carries each active rule's
                   local features (constraint-centric perception on the DP backbone)
  factorized_unet  the factorized model with UNet experts

Rule-local features express the relevant state in the rule's own frame (the
post, the duct, the gap, the peg).
"""
import torch
import torch.nn as nn

from ..models import MonoTransformer, ResMLP, timestep_emb
from ..ms.unet import DPUNet
from .rules import NC
from .obs import OBS_DIM, SLICE

PDIM = 4
F_RULE = 16
F_LOCAL = F_RULE
S = 10.0                    # position scale (metres -> decimetres)
TABLE_Z = 0.82


def _g(o, k):
    return o[:, SLICE[k]]


def _rot(r6):
    a, b = r6[:, :3], r6[:, 3:]
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], -1)        # columns


def _in_frame(R, origin, p):
    return torch.einsum("bji,bj->bi", R, p - origin)                 # R^T (p - origin)


def rule_params(o):
    """(B, NC, PDIM) raw rule parameters from a raw observation: post xy, duct y/h, gap xy/w/h,
    peg axis, key direction, and nothing for the force rule."""
    B = o.shape[0]
    prm = torch.zeros(B, NC, PDIM, device=o.device)
    prm[:, 0, :2] = _g(o, "post")
    prm[:, 1, :2] = _g(o, "duct")
    prm[:, 2] = _g(o, "gap")
    prm[:, 3, :3] = _rot(_g(o, "peg_r"))[:, :, 2]
    prm[:, 4, :2] = _g(o, "key")
    return prm


NUT_HANDLE = 0.054


def base_features(o):
    """Progress only: robot state, the tool and peg poses, the nut relative to the peg (position and rotation:
    the square nut must match the peg's yaw), the handle and nut centre in the tool frame (what the grasp and
    the carry are aimed at)."""
    peg, tool, nut = _g(o, "peg_p"), _g(o, "tool_p"), _g(o, "nut_p")
    Rt, Rn = _rot(_g(o, "tool_r")), _rot(_g(o, "nut_r"))
    handle = nut + NUT_HANDLE * Rn[:, :, 0]
    Rp = _rot(_g(o, "peg_r"))
    nut_r_in_peg = torch.einsum("bji,bjk->bik", Rp, Rn)[:, :, :2].transpose(1, 2).flatten(1)
    origin = torch.tensor([0.0, 0.0, TABLE_Z], device=o.device)
    # absolute tool and peg positions: the actions are absolute tool targets
    return torch.cat([S * _g(o, "fingers"), S * (tool - origin), S * (peg - origin), S * (tool - peg),
                      _g(o, "tool_r"), S * (nut - peg),
                      _g(o, "nut_r"), _g(o, "peg_r"), nut_r_in_peg, S * _in_frame(Rt, tool, handle),
                      S * _in_frame(Rt, tool, nut), _g(o, "t")], -1)


BASE_DIM = 2 + 3 + 3 + 3 + 6 + 3 + 6 + 6 + 6 + 3 + 3 + 1


def local_features(o):
    """(B, NC, F_LOCAL): per rule, that rule's state in its own frame."""
    q, tool, nut, peg = _g(o, "q"), _g(o, "tool_p"), _g(o, "nut_p"), _g(o, "peg_p")
    tz, nz = S * (tool[:, 2:] - TABLE_Z), S * (nut[:, 2:] - TABLE_Z)
    post, duct, gap = _g(o, "post"), _g(o, "duct"), _g(o, "gap")
    Rp = _rot(_g(o, "peg_r"))
    Rn = _rot(_g(o, "nut_r"))
    nut_in_peg = _in_frame(Rp, peg, nut)
    nut_r_in_peg = torch.einsum("bji,bjk->bik", Rp, Rn)[:, :, :2].transpose(1, 2).flatten(1)
    key = torch.cat([_g(o, "key"), torch.zeros_like(tz)], -1)
    key_in_peg = torch.einsum("bji,bj->bi", Rp, key)[:, :2]
    feats = [
        # O: the post, horizontally; heights for the forearm clearance
        [S * (tool[:, :2] - post), S * (nut[:, :2] - post), S * (peg[:, :2] - post), tz, nz],
        # L: the duct spans x; distances along y and heights above the duct top
        [S * (tool[:, 1:2] - duct[:, :1]), S * (nut[:, 1:2] - duct[:, :1]), S * (peg[:, 1:2] - duct[:, :1]),
         tz - S * duct[:, 1:], nz - S * duct[:, 1:]],
        # G: the gap centre, its width and height, and the tool orientation for passing through
        [S * (tool[:, :2] - gap[:, :2]), S * (nut[:, :2] - gap[:, :2]), S * (peg[:, :2] - gap[:, :2]),
         S * gap[:, 2:], tz, nz, _g(o, "tool_r")[:, :3]],
        # I: nut and tool in the peg frame
        [S * nut_in_peg, nut_r_in_peg, S * _in_frame(Rp, peg, tool), Rp[:, :, 2]],
        # Y: handle direction against the key, both in the peg frame
        [nut_r_in_peg[:, :3], key_in_peg, S * nut_in_peg],
        # F: wrist force/torque and the nut's seat depth
        [_g(o, "ft") / 10.0, S * nut_in_peg, S * _g(o, "fingers")],
    ]
    out = torch.zeros(o.shape[0], NC, F_LOCAL, device=o.device)
    for i, f in enumerate(feats):
        f = torch.cat(f, -1)
        out[:, i, :f.shape[1]] = f
    return out


class _Raw(nn.Module):
    """Holds the observation normaliser so features can be computed from raw observations."""

    def __init__(self):
        super().__init__()
        self.register_buffer("om", torch.zeros(OBS_DIM))
        self.register_buffer("os", torch.ones(OBS_DIM))

    def set_norm(self, om, os):
        self.om.copy_(om)
        self.os.copy_(os)

    def raw(self, obs):
        return obs * self.os + self.om


class FactorizedLocal(_Raw):
    """Ours: eps = base(progress) + sum over active rules of expert_i(local features of rule i)."""

    def __init__(self, adim, width=256, depth=4):
        super().__init__()
        self.base = ResMLP(adim + 64 + BASE_DIM, adim, 2 * width, depth)
        self.heads = nn.ModuleList(ResMLP(adim + 64 + F_LOCAL, adim, width, depth) for _ in range(NC))

    def forward(self, a, t, obs, prm, mask):
        raw = self.raw(obs)
        te = timestep_emb(t)
        eps = self.base(torch.cat([a, te, base_features(raw)], -1))
        loc = local_features(raw)
        active = mask.bool()
        for i, h in enumerate(self.heads):
            idx = active[:, i].nonzero(as_tuple=True)[0]
            if idx.numel():
                eps = eps.index_add(0, idx, h(torch.cat([a[idx], te[idx], loc[idx, i]], -1)))
        return eps


class MonoLocalTransformer(_Raw):
    """Monolithic transformer whose rule tokens carry the rule-local features (and raw parameters)."""

    def __init__(self, adim, d=256, layers=4, heads=4):
        super().__init__()
        self.a_in = nn.Linear(adim, d)
        self.t_in = nn.Sequential(nn.Linear(64, d), nn.GELU(), nn.Linear(d, d))
        self.o_in = nn.Linear(OBS_DIM, d)
        self.c_in = nn.ModuleList(nn.Linear(PDIM + F_LOCAL, d) for _ in range(NC))
        self.c_type = nn.Parameter(torch.randn(NC, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, adim))

    def forward(self, a, t, obs, prm, mask):
        c = torch.cat([prm, local_features(self.raw(obs))], -1) * mask[..., None]
        tok = [self.a_in(a) + self.t_in(timestep_emb(t)), self.o_in(obs)]
        tok_c = torch.stack([self.c_in[i](c[:, i]) for i in range(NC)], 1) + self.c_type
        x = torch.cat([tok[0][:, None], tok[1][:, None], tok_c], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :2]), 1 - mask], 1).bool()
        return self.out(self.enc(x, src_key_padding_mask=pad)[:, 0])


class UNetLocal(_Raw):
    """Diffusion Policy's UNet conditioned on the observation and, per active rule, its raw parameters
    and its local features."""

    def __init__(self, adim, horizon):
        super().__init__()
        self.net = DPUNet(adim, horizon, obs_dim=OBS_DIM, nc=NC, pdim=PDIM + F_LOCAL, down_dims=(64, 128, 256))

    def forward(self, a, t, obs, prm, mask):
        return self.net(a, t, obs, torch.cat([prm, local_features(self.raw(obs))], -1), mask)


class FactorizedUNet(_Raw):
    """eps = base UNet(progress features) + sum over active rules of a UNet expert on that rule's local
    features."""

    def __init__(self, adim, horizon):
        super().__init__()
        self.base = DPUNet(adim, horizon, obs_dim=BASE_DIM, nc=0, pdim=0, down_dims=(64, 128, 256))
        self.heads = nn.ModuleList(DPUNet(adim, horizon, obs_dim=F_LOCAL, nc=0, pdim=0, down_dims=(32, 64, 128))
                                   for _ in range(NC))

    def forward(self, a, t, obs, prm, mask):
        raw = self.raw(obs)
        none, none_m = torch.zeros(a.shape[0], 0, 0, device=a.device), torch.zeros(a.shape[0], 0, device=a.device)
        eps = self.base(a, t, base_features(raw), none, none_m)
        loc = local_features(raw)
        active = mask.bool()
        for i, h in enumerate(self.heads):
            idx = active[:, i].nonzero(as_tuple=True)[0]
            if idx.numel():
                eps = eps.index_add(0, idx, h(a[idx], t[idx], loc[idx, i], none[idx], none_m[idx]))
        return eps


class FactorizedGlobal(nn.Module):
    """Ablation of FactorizedUNet without rule-local inputs: the same additive per-rule experts, but the base
    and every expert see the full (normalised) observation."""

    def __init__(self, adim, horizon):
        super().__init__()
        self.base = DPUNet(adim, horizon, obs_dim=OBS_DIM, nc=0, pdim=0, down_dims=(64, 128, 256))
        self.heads = nn.ModuleList(DPUNet(adim, horizon, obs_dim=OBS_DIM, nc=0, pdim=0, down_dims=(32, 64, 128))
                                   for _ in range(NC))

    def forward(self, a, t, obs, prm, mask):
        none, none_m = torch.zeros(a.shape[0], 0, 0, device=a.device), torch.zeros(a.shape[0], 0, device=a.device)
        eps = self.base(a, t, obs, none, none_m)
        active = mask.bool()
        for i, h in enumerate(self.heads):
            idx = active[:, i].nonzero(as_tuple=True)[0]
            if idx.numel():
                eps = eps.index_add(0, idx, h(a[idx], t[idx], obs[idx], none[idx], none_m[idx]))
        return eps


def build_model(name, adim, horizon):
    if name in ("sdp", "dpt_dense"):    # Sparse Diffusion Policy baseline and its dense backbone (sdp.py)
        from .sdp import build_sdp
        return build_sdp(name, adim, horizon)
    if name == "factorized_global":
        return FactorizedGlobal(adim, horizon)
    if name == "factorized_local":
        return FactorizedLocal(adim)
    if name == "mono_local_tf":
        return MonoLocalTransformer(adim)
    if name == "mono_tf":
        return MonoTransformer(adim, d=256, obs_dim=OBS_DIM, nc=NC, pdim=PDIM)
    if name == "dp_unet_local":
        return UNetLocal(adim, horizon)
    if name == "factorized_unet":
        return FactorizedUNet(adim, horizon)
    if name == "dp_unet_large":         # capacity-matched to factorized_unet (~12M parameters)
        return DPUNet(adim, horizon, obs_dim=OBS_DIM, nc=NC, pdim=PDIM, down_dims=(104, 208, 416))
    if name == "dp_unet":
        return DPUNet(adim, horizon, obs_dim=OBS_DIM, nc=NC, pdim=PDIM, down_dims=(64, 128, 256))
    raise ValueError(name)


MODELS = ["dp_unet_local", "factorized_unet", "factorized_global", "dp_unet_large", "factorized_local", "mono_local_tf", "mono_tf", "dp_unet", "sdp", "dpt_dense"]
