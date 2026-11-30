"""Planar constrained-carry environment: an object with pose (x, y, theta) must be
moved from a start to a goal while satisfying any subset of five simultaneous
geometric constraints. Kinematic (no physics); everything is batched on torch."""
import math
import torch

T = 48          # episode length (actions)
K_APP = 8       # number of final steps that must lie on the approach axis
ORIENT_T = 10   # orientation must be reached by this step
NAMES = ["obstacle", "gate", "approach", "orient", "speed"]
SHORT = ["O", "G", "A", "R", "S"]
NC = len(NAMES)
PDIM = 4
V_SLOW = 0.025
V_MAX = 0.07    # max translation per step
W_MAX = 0.15    # max rotation per step
ZONE_R = 0.2
GATE_TOL = 0.08


def combo_name(combo):
    return "".join(SHORT[c] for c in sorted(combo)) or "-"


def parse_combo(name):
    return tuple(sorted(SHORT.index(ch) for ch in name)) if name != "-" else ()


def _u(gen, n, lo, hi, device):
    return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)


def _sign(gen, n, device):
    return torch.where(torch.rand(n, generator=gen, device=device) < 0.5, -1.0, 1.0)


def sample_episodes(n, combo, seed, device="cuda"):
    """Constraint parameters are always sampled for all five constraints (same RNG
    stream regardless of combo), so a given seed yields identical start/goal states
    for every combo and every model."""
    gen = torch.Generator(device=device).manual_seed(seed)
    p0 = torch.stack([_u(gen, n, -0.9, -0.6, device), _u(gen, n, -0.5, 0.5, device)], -1)
    g = torch.stack([_u(gen, n, 0.6, 0.9, device), _u(gen, n, -0.5, 0.5, device)], -1)
    th0 = _u(gen, n, -1.0, 1.0, device)
    d = g - p0
    u = d / d.norm(dim=-1, keepdim=True)
    nrm = torch.stack([-u[:, 1], u[:, 0]], -1)

    params = torch.zeros(n, NC, PDIM, device=device)
    # obstacle: disk near the straight-line path
    c = p0 + _u(gen, n, 0.35, 0.65, device)[:, None] * d + _u(gen, n, -0.08, 0.08, device)[:, None] * nrm
    params[:, 0, :2] = c
    params[:, 0, 2] = _u(gen, n, 0.12, 0.2, device)
    # gate: via-point well off the straight line (forces a detour)
    w = p0 + _u(gen, n, 0.3, 0.7, device)[:, None] * d + (_sign(gen, n, device) * _u(gen, n, 0.4, 0.55, device))[:, None] * nrm
    params[:, 1, :2] = w
    # approach: final motion direction, rotated away from the straight-line direction
    phi = torch.atan2(u[:, 1], u[:, 0]) + _sign(gen, n, device) * _u(gen, n, 0.6, 1.3, device)
    params[:, 2, 0], params[:, 2, 1] = torch.cos(phi), torch.sin(phi)
    # orient: target heading to reach and hold
    params[:, 3, 0] = th0 + _sign(gen, n, device) * _u(gen, n, 0.5, 1.2, device)
    # speed: slow zone on the path
    params[:, 4, :2] = p0 + _u(gen, n, 0.3, 0.7, device)[:, None] * d + _u(gen, n, -0.1, 0.1, device)[:, None] * nrm

    mask = torch.zeros(n, NC, device=device)
    for ci in combo:
        mask[:, ci] = 1.0
    x0 = torch.cat([p0, th0[:, None]], -1)
    return {"x0": x0, "g": g, "params": params, "mask": mask}


def _densify(P, sub=4):
    """Linearly interpolate between consecutive points so checks catch tunnelling."""
    a, b = P[:, :-1], P[:, 1:]
    s = torch.linspace(0, 1, sub + 1, device=P.device)[:-1]
    pts = a[:, :, None] + s[None, None, :, None] * (b - a)[:, :, None]
    return torch.cat([pts.flatten(1, 2), P[:, -1:]], 1)


# ---------------------------------------------------------------- expert cost
def expert_cost(X, ep):
    """X: (n, T, 3) states x_1..x_T. Returns per-episode cost (n,)."""
    m = ep["mask"]
    prm = ep["params"]
    full = torch.cat([ep["x0"][:, None], X], 1)
    P, th = full[..., :2], full[..., 2]
    dP = P[:, 1:] - P[:, :-1]
    dth = th[:, 1:] - th[:, :-1]
    c = 4.0 * (dP ** 2).sum((-1, -2)) + 1.0 * (dth ** 2).sum(-1)
    c = c + 4.0 * ((dP[:, 1:] - dP[:, :-1]) ** 2).sum((-1, -2)) + 1.0 * ((dth[:, 1:] - dth[:, :-1]) ** 2).sum(-1)
    c = c + 300.0 * ((P[:, -1] - ep["g"]) ** 2).sum(-1)
    c = c + 3000.0 * (torch.relu(dP.norm(dim=-1) - V_MAX) ** 2).sum(-1)
    c = c + 3000.0 * (torch.relu(dth.abs() - W_MAX) ** 2).sum(-1)

    Pd = _densify(P)
    # obstacle
    dist = (Pd - prm[:, None, 0, :2]).norm(dim=-1)
    c = c + m[:, 0] * 3000.0 * (torch.relu(prm[:, None, 0, 2] + 0.03 - dist) ** 2).sum(-1)
    # gate (soft-min distance to via-point)
    d2 = ((Pd - prm[:, None, 1, :2]) ** 2).sum(-1)
    smin = -1e-3 * torch.logsumexp(-d2 / 1e-3, -1)
    c = c + m[:, 1] * 300.0 * torch.relu(smin - 0.03 ** 2) * 100.0
    # approach: last K_APP+1 points on the axis through g, arriving along +dir
    ua = prm[:, 2, :2]
    na = torch.stack([-ua[:, 1], ua[:, 0]], -1)
    rel = P[:, -(K_APP + 1):] - ep["g"][:, None]
    lat = (rel * na[:, None]).sum(-1)
    s = (rel * ua[:, None]).sum(-1)
    app = (lat ** 2).sum(-1) + (torch.relu(s) ** 2).sum(-1) + torch.relu(s[:, 0] + 0.28) ** 2
    c = c + m[:, 2] * 2000.0 * app
    # orient
    c = c + m[:, 3] * 200.0 * ((th[:, ORIENT_T:] - prm[:, None, 3, 0]) ** 2).sum(-1)
    # speed in zone
    mid = 0.5 * (P[:, 1:] + P[:, :-1])
    inz = torch.sigmoid((ZONE_R + 0.03 - (mid - prm[:, None, 4, :2]).norm(dim=-1)) / 0.01)
    step = dP.norm(dim=-1)
    c = c + m[:, 4] * 5000.0 * (inz * torch.relu(step - 0.9 * V_SLOW) ** 2).sum(-1)
    return c


def expert_solve(ep, iters=2500, seed=0):
    n = ep["x0"].shape[0]
    gen = torch.Generator(device=ep["x0"].device).manual_seed(seed)
    s = torch.linspace(1.0 / T, 1.0, T, device=ep["x0"].device)
    P = ep["x0"][:, None, :2] + s[None, :, None] * (ep["g"] - ep["x0"][:, :2])[:, None]
    P = P + 0.02 * torch.randn(P.shape, generator=gen, device=P.device)
    th = ep["x0"][:, None, 2].expand(n, T)
    X = torch.cat([P, th[..., None]], -1).clone().requires_grad_(True)
    opt = torch.optim.Adam([X], lr=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=5e-4)
    for _ in range(iters):
        opt.zero_grad()
        expert_cost(X, ep).sum().backward()
        opt.step()
        sched.step()
    return torch.cat([ep["x0"][:, None], X.detach()], 1)  # (n, T+1, 3)


# ---------------------------------------------------------------- evaluation
def check(traj, ep):
    """traj: (n, T+1, 3). Returns dict of per-episode pass flags and violation
    magnitudes. Only active constraints count towards success."""
    m = ep["mask"].bool()
    prm = ep["params"]
    P, th = traj[..., :2], traj[..., 2]
    Pd = _densify(P)
    out = {}
    goal_err = (P[:, -1] - ep["g"]).norm(dim=-1)
    out["goal_err"] = goal_err
    passes = {"goal": goal_err <= 0.05}

    pen = torch.relu(prm[:, 0, 2] - (Pd - prm[:, None, 0, :2]).norm(dim=-1).min(-1).values)
    out["obstacle_viol"] = pen
    passes["obstacle"] = pen <= 0.01

    gmiss = torch.relu((Pd - prm[:, None, 1, :2]).norm(dim=-1).min(-1).values - GATE_TOL)
    out["gate_viol"] = gmiss
    passes["gate"] = gmiss <= 0.0

    ua = prm[:, 2, :2]
    na = torch.stack([-ua[:, 1], ua[:, 0]], -1)
    rel = P[:, -(K_APP + 1):] - ep["g"][:, None]
    lat = (rel * na[:, None]).sum(-1).abs().max(-1).values
    s = (rel * ua[:, None]).sum(-1)
    out["approach_viol"] = lat
    passes["approach"] = (lat <= 0.05) & (s.max(-1).values <= 0.02) & (s[:, 0] <= -0.2)

    oerr = (th[:, ORIENT_T + 2:] - prm[:, None, 3, 0]).abs().max(-1).values
    out["orient_viol"] = oerr
    passes["orient"] = oerr <= 0.15

    mid = 0.5 * (P[:, 1:] + P[:, :-1])
    inz = (mid - prm[:, None, 4, :2]).norm(dim=-1) <= ZONE_R
    step = (P[:, 1:] - P[:, :-1]).norm(dim=-1)
    excess = torch.where(inz, step / V_SLOW - 1.0, torch.zeros_like(step)).clamp(min=0).max(-1).values
    out["speed_viol"] = excess
    passes["speed"] = excess <= 0.25

    ok = passes["goal"].clone()
    for i, name in enumerate(NAMES):
        ok &= passes[name] | ~m[:, i]
    out["success"] = ok
    for k, v in passes.items():
        out["pass_" + k] = v
    return out
