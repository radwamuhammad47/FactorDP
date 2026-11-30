"""Search-based expert: a batched shortest-path planner on a 4-D grid of TCP
poses (x, y, z, yaw), as a non-additive alternative to plan_carry.

Every constraint is a hard feasibility rule on grid cells, not a cost term:
  table   object bottom above the table (low level allowed only near the goal)
  O/L/G   collision of hand/wrist/forearm/fingers/object boxes with fixtures
          (Minkowski sums of axis-aligned boxes, painted with a margin)
  G       object bottom below 6 cm inside the doorway band
  S       object bottom on the lowest level everywhere
  Y       goal cells only at the target yaw
  I       goal is a pre-insertion pose above the cup; a straight approach along
          the cup axis with the cup's tilt is appended
A wavefront (Bellman-Ford over 26 position neighbours + yaw steps) gives the
cost-to-go; the greedy path is shortened by string pulling against the same
occupancy grid and resampled to K_CARRY steps. The result has the shape of
plan_carry's output so execute_carry and the physics success filter are shared.
"""
import math

import torch
import torch.nn.functional as F

from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix

from .env import CUP_DEPTH, CUP_IN, CUP_T, GAP, LOW_HALF, PILLAR_HALF, SHORT, WALL_HALF, tcp_rotation
from .expert import K_CARRY, Proxy, finger_points, robot_points, wrap_half_pi

RES = 0.015
X_RANGE = (-0.30, 0.22)
Y_RANGE = (-0.36, 0.36)
NZ = 16
NA = 9                      # yaw offsets -90..90 deg from the grasp yaw, 22.5 deg apart
DA = math.pi / 8
MARGIN = 0.012
YAW_COST = 0.01             # metres-equivalent per yaw bin
GATE_BOTTOM = 0.10            # env requires < 2 * WALL_HALF[2] - 0.01 = 0.11 within 3 cm of the wall line
K_INSERT = 16
PRE_INSERT = 0.08
INF = 1e9


def _robot_boxes(grip_w):
    """TCP-frame boxes (centre, half) for hand, wrist, forearm and the two fingers; (n, 5, 2, 3)."""
    n = grip_w.shape[0]
    dev = grip_w.device
    fixed = torch.tensor([[[0, 0, -0.083], [0.035, 0.105, 0.05]],
                          [[0, 0, -0.13], [0.09, 0.09, 0.03]],
                          [[0, 0, -0.225], [0.11, 0.11, 0.07]]], device=dev).expand(n, 3, 2, 3)
    fing = torch.zeros(n, 2, 2, 3, device=dev)
    for k, s in enumerate((1, -1)):
        fing[:, k, 0, 1] = s * (grip_w + 0.006)
        fing[:, k, 0, 2] = -0.012
        fing[:, k, 1] = torch.tensor([0.012, 0.006, 0.02], device=dev)
    return torch.cat([fixed, fing], 1)


def _fixture_boxes(u):
    """World AABBs (lo, hi) of active fixtures, inflated by MARGIN, and whether the
    object is checked against them (the cup only blocks the robot; the object's
    entry into the cup is the appended straight insertion). Returns lists of
    (lo (n,3), hi (n,3), active (n,), obj_ok)."""
    dev = u.device
    fp = u.fix_pose
    m = u.cmask
    out = []
    add = lambda c, h, k, obj: out.append((c - h - MARGIN, c + h + MARGIN, m[:, SHORT.index(k)], obj))
    add(fp["O"][:, :3], torch.tensor(PILLAR_HALF, device=dev), "O", True)
    add(fp["L"][:, :3], torch.tensor(LOW_HALF, device=dev), "L", True)
    off = GAP / 2 + WALL_HALF[0]
    for sgn in (-1, 1):
        add(fp["G"][:, :3] + torch.tensor([sgn * off, 0, 0], device=dev), torch.tensor(WALL_HALF, device=dev), "G", True)
    # cup: AABB of its tilted outer shell
    Rc = quaternion_to_matrix(fp["I"][:, 3:])
    w = CUP_IN + 2 * CUP_T
    corners = torch.tensor([[i * w, j * w, k] for i in (-1, 1) for j in (-1, 1) for k in (-2 * CUP_T, CUP_DEPTH)],
                           device=dev).float()
    world = corners[None] @ Rc.transpose(1, 2) + fp["I"][:, None, :3]
    lo, hi = world.min(1).values, world.max(1).values
    out.append((lo - MARGIN, hi + MARGIN, m[:, SHORT.index("I")], False))
    return out


class Grid:
    def __init__(self, u, tcp_z0, yaw_grasp):
        self.n, self.dev = u.num_envs, u.device
        self.x0, self.y0 = X_RANGE[0], Y_RANGE[0]
        self.NX = int(round((X_RANGE[1] - X_RANGE[0]) / RES)) + 1
        self.NY = int(round((Y_RANGE[1] - Y_RANGE[0]) / RES)) + 1
        self.z0 = tcp_z0                                       # (n,) TCP height of level 0
        self.yaws = yaw_grasp[:, None] + (torch.arange(NA, device=self.dev) - NA // 2) * DA   # (n, NA)

    def centres(self):
        ix = self.x0 + RES * torch.arange(self.NX, device=self.dev)
        iy = self.y0 + RES * torch.arange(self.NY, device=self.dev)
        iz = RES * torch.arange(NZ, device=self.dev)
        return ix, iy, iz

    def index(self, p):
        """World TCP positions (n, 3) -> nearest (ix, iy, iz), clamped."""
        ix = ((p[:, 0] - self.x0) / RES).round().long().clamp(0, self.NX - 1)
        iy = ((p[:, 1] - self.y0) / RES).round().long().clamp(0, self.NY - 1)
        iz = ((p[:, 2] - self.z0) / RES).round().long().clamp(0, NZ - 1)
        return ix, iy, iz

    def position(self, ix, iy, iz):
        return torch.stack([self.x0 + RES * ix, self.y0 + RES * iy, self.z0[:, None] * 0 + RES * iz], -1)

    def paint(self, lo, hi, weight):
        """Mark cells whose centre lies in [lo, hi]. lo/hi (n, A, B, 3) relative to the
        grid origin in metres; weight (n, A, B). Returns occupancy (n, A, X, Y, Z)."""
        n, A, B, _ = lo.shape
        size = torch.tensor([self.NX, self.NY, NZ], device=self.dev)
        i_lo = torch.ceil(lo / RES).long().clamp(min=0)
        i_hi = torch.floor(hi / RES).long()
        i_hi = torch.minimum(i_hi, size - 1)
        valid = (i_lo <= i_hi).all(-1) & (weight > 0)
        diff = torch.zeros(n, A, self.NX + 1, self.NY + 1, NZ + 1, device=self.dev)
        nidx = torch.arange(n, device=self.dev)[:, None, None].expand(n, A, B)
        aidx = torch.arange(A, device=self.dev)[None, :, None].expand(n, A, B)
        v = valid.float()
        for cx in (0, 1):
            for cy in (0, 1):
                for cz in (0, 1):
                    sx = i_hi[..., 0] + 1 if cx else i_lo[..., 0]
                    sy = i_hi[..., 1] + 1 if cy else i_lo[..., 1]
                    sz = i_hi[..., 2] + 1 if cz else i_lo[..., 2]
                    sign = (-1) ** (cx + cy + cz)
                    diff.index_put_((nidx[valid], aidx[valid], sx[valid].clamp(max=self.NX), sy[valid].clamp(max=self.NY),
                                     sz[valid].clamp(max=NZ)), sign * v[valid], accumulate=True)
        occ = diff.cumsum(2).cumsum(3).cumsum(4)[:, :, :self.NX, :self.NY, :NZ]
        return occ > 0.5


def _shift(D, s):
    """Value of the neighbour at offset s=(da, dx, dy, dz) for every cell; INF outside."""
    pads = []
    for d in reversed(s):                  # F.pad wants last dim first
        pads += [max(-d, 0), max(d, 0)]
    P = F.pad(D, pads, value=INF)
    sl = [slice(None)]
    for k, d in enumerate(s):
        L = D.shape[k + 1]
        sl.append(slice(max(d, 0), max(d, 0) + L))
    return P[tuple(sl)]


MOVES = [(0, dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
MOVES += [(1, 0, 0, 0), (-1, 0, 0, 0)]
MOVE_COST = [RES * math.sqrt(dx * dx + dy * dy + dz * dz) if da == 0 else YAW_COST for da, dx, dy, dz in MOVES]


def plan_search(u, yaw_grasp, **_):
    dev, n = u.device, u.num_envs
    m = u.cmask
    p_tcp = u.agent.tcp.pose.p.clone()
    R_tcp = quaternion_to_matrix(u.agent.tcp.pose.q)
    R_obj = quaternion_to_matrix(u.obj.pose.q)
    rel_R = R_tcp.transpose(1, 2) @ R_obj
    rel_p = (R_tcp.transpose(1, 2) @ (u.obj.pose.p - p_tcp)[..., None])[..., 0]
    half = u.obj_half
    s = torch.tensor([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                      if (i, j, k) != (0, 0, 0)], device=dev).float()
    obj_in_tcp = (s[None] * half[:, None]) @ rel_R.transpose(1, 2) + rel_p[:, None]      # (n, 26, 3)
    grip_w = torch.minimum(half[:, 0], half[:, 1])
    yaw_off = torch.atan2(R_obj[:, 1, 0], R_obj[:, 0, 0]) - yaw_grasp

    # level 0 = object bottom 2 mm above the table (TCP frame z points down, so bottom is max local z)
    bottom_below_tcp = (obj_in_tcp[..., 2]).max(-1).values        # with yaw-only rotation, local z -> -world z
    tcp_z0 = 0.002 + bottom_below_tcp
    yaw_ref = (yaw_grasp / DA).round() * DA          # absolute bins, so gap-aligned yaws always exist
    g = Grid(u, tcp_z0, yaw_ref)
    ix_c, iy_c, iz_c = g.centres()

    # ---- occupancy
    rb = _robot_boxes(grip_w)                                              # (n, 5, 2, 3)
    ob_lo, ob_hi = obj_in_tcp.min(1).values, obj_in_tcp.max(1).values
    ob = torch.stack([(ob_lo + ob_hi) / 2, (ob_hi - ob_lo) / 2], 1)[:, None]  # (n, 1, 2, 3)
    boxes = torch.cat([rb, ob], 1)                                         # (n, 6, 2, 3); last is the object
    Rk = tcp_rotation(g.yaws.reshape(-1), torch.zeros(n * NA, 2, device=dev)).view(n, NA, 3, 3)
    c_w = torch.einsum("najk,nbk->nabj", Rk, boxes[:, :, 0])              # (n, NA, 6, 3) world offsets
    h_w = torch.einsum("najk,nbk->nabj", Rk.abs(), boxes[:, :, 1])
    origin = torch.stack([torch.full_like(tcp_z0, g.x0), torch.full_like(tcp_z0, g.y0), tcp_z0], -1)  # (n, 3)
    los, his, ws = [], [], []
    for lo, hi, act, obj_ok in _fixture_boxes(u):
        for b in range(boxes.shape[1]):
            if b == 5 and not obj_ok:
                continue
            # TCP positions where box b overlaps the fixture: [lo - (c+h), hi - (c-h)]
            los.append(lo[:, None] - (c_w[:, :, b] + h_w[:, :, b]) - origin[:, None])
            his.append(hi[:, None] - (c_w[:, :, b] - h_w[:, :, b]) - origin[:, None])
            ws.append(act[:, None].expand(n, NA))
    occ = g.paint(torch.stack(los, 2), torch.stack(his, 2), torch.stack(ws, 2))

    # table: robot boxes must stay 4 mm above it (object handled by the level rules below)
    tcp_z = tcp_z0[:, None] + iz_c[None]                                   # (n, Z)
    rob_bottom = (c_w[:, :, :5, 2] - h_w[:, :, :5, 2]).min(-1).values      # (n, NA)
    occ |= ((tcp_z[:, None] + rob_bottom[..., None]) < 0.004)[:, :, None, None, :]
    # object level rules
    goal = u.goal_xy
    obj_xy_c = torch.stack(torch.meshgrid(ix_c, iy_c, indexing="ij"), -1)  # TCP xy ~ object xy (centred grasp)
    near_goal = (obj_xy_c[None] - goal[:, None, None]).norm(dim=-1) < 0.03  # (n, X, Y)
    lvl0 = torch.zeros(n, 1, g.NX, g.NY, NZ, dtype=torch.bool, device=dev)
    lvl0[..., 0] = True
    slide = m[:, 5].bool()[:, None, None, None, None]
    occ |= lvl0 & ~near_goal[:, None, :, :, None] & ~slide                # only touch down at the goal
    occ |= (~lvl0) & slide                                                # slide: lowest level only
    band = (iy_c[None] - u.cparams[:, 2, 1:2]).abs() < 0.036      # (n, Y)
    high = (iz_c * 1.0 + 0.002) > GATE_BOTTOM                             # (Z,)
    gate = m[:, 2].bool()[:, None, None] & band[:, None, :]
    occ |= (gate[:, None, :, :, None] & high[None, None, None, None]).expand_as(occ)

    # ---- goal cells
    axis = u.cparams[:, 3, :3]
    hz = half[:, 2]
    ins = m[:, 3].bool()
    yaw_t = u.yaw_target
    obj_yaw0 = yaw_grasp + yaw_off
    yaw_goal_obj = obj_yaw0 + wrap_half_pi(yaw_t - obj_yaw0)
    yaw_goal_tcp = yaw_goal_obj - yaw_off
    a_goal = ((wrap_half_pi(yaw_goal_tcp - yaw_ref) / DA).round().long() + NA // 2).clamp(0, NA - 1)
    end_obj = torch.where(ins[:, None], u.cup_floor + axis * (hz[:, None] + 0.004),
                          torch.cat([goal, (hz + 0.003)[:, None]], -1))
    pre_obj = torch.where(ins[:, None], end_obj + axis * PRE_INSERT, end_obj)
    # grid goal: object centre sits rel_p_z below the TCP; the small xy offset is applied exactly later
    goal_tcp = pre_obj.clone()
    goal_tcp[:, 2] = pre_obj[:, 2] + rel_p[:, 2]
    gx, gy, gz = g.index(goal_tcp)
    goal_mask = torch.zeros_like(occ)
    ar = torch.arange(n, device=dev)
    yaw_any = ~m[:, 4].bool()
    for a in range(NA):
        sel = yaw_any | (a_goal == a)
        goal_mask[ar[sel], a, gx[sel], gy[sel], gz[sel]] = True
    occ &= ~goal_mask

    # ---- wavefront
    D = torch.where(goal_mask, 0.0, INF)
    blocked = occ
    for it in range(400):
        Dn = D
        for mv, c in zip(MOVES, MOVE_COST):
            Dn = torch.minimum(Dn, _shift(D, mv) + c)
        Dn = torch.where(blocked, INF, Dn)
        if torch.equal(Dn, D):
            break
        D = Dn

    # ---- greedy descent from the start cell
    if m[0, 5] > 0:         # slide: start at the lowest level under the grasp
        start = p_tcp.clone()
        start[:, 2] = tcp_z0
    else:
        start = p_tcp
    sx, sy, sz = g.index(start)
    sa = torch.full_like(sx, NA // 2)
    cur = torch.stack([sa, sx, sy, sz], -1)
    ok = D[ar, sa, sx, sy, sz] < INF / 2
    path = [cur]
    mv_t = torch.tensor(MOVES, device=dev)
    lim = torch.tensor([NA, g.NX, g.NY, NZ], device=dev)
    for _ in range(400):
        nb = cur[:, None] + mv_t[None]                                    # (n, M, 4)
        inside = ((nb >= 0) & (nb < lim)).all(-1)
        nbc = torch.minimum(nb.clamp(min=0), lim - 1)
        dn = D[ar[:, None], nbc[..., 0], nbc[..., 1], nbc[..., 2], nbc[..., 3]]
        dn = torch.where(inside, dn + torch.tensor(MOVE_COST, device=dev), INF)
        best = dn.argmin(1)
        here = D[ar, cur[:, 0], cur[:, 1], cur[:, 2], cur[:, 3]]
        done = (here <= 0) | ~ok
        cur = torch.where(done[:, None], cur, nbc[ar, best])
        path.append(cur)
        if done.all():
            break
    cells = torch.stack(path, 1)                                          # (n, L, 4)

    # ---- continuous waypoints: exact start, cell centres, exact pre-goal
    def cell_pose(c):
        pos = torch.stack([g.x0 + RES * c[..., 1], g.y0 + RES * c[..., 2], tcp_z0[:, None] + RES * c[..., 3]], -1)
        yaw = yaw_ref[:, None] + (c[..., 0] - NA // 2) * DA
        return pos, yaw

    wp, wy = cell_pose(cells)
    yaw_end = torch.where(m[:, 4].bool(), yaw_ref + wrap_half_pi(yaw_goal_tcp - yaw_ref), wy[:, -1])
    R_end = tcp_rotation(yaw_end, torch.zeros(n, 2, device=dev))
    goal_exact = pre_obj - (R_end @ rel_p[..., None])[..., 0]
    wp = torch.cat([p_tcp[:, None], start[:, None], wp, goal_exact[:, None]], 1)
    wy = torch.cat([yaw_grasp[:, None], yaw_grasp[:, None], wy, yaw_end[:, None]], 1)

    # ---- string pulling against the occupancy grid
    def free(p, y):
        P = p.shape[1]
        flat = p.reshape(n * P, 3)
        ix = ((flat[:, 0] - g.x0) / RES).round().long().clamp(0, g.NX - 1).view(n, P)
        iy = ((flat[:, 1] - g.y0) / RES).round().long().clamp(0, g.NY - 1).view(n, P)
        iz = ((p[..., 2] - tcp_z0[:, None]) / RES).round().long().clamp(0, NZ - 1)
        ia = ((wrap_half_pi(y - yaw_ref[:, None]) / DA).round().long() + NA // 2).clamp(0, NA - 1)
        return ~occ[ar[:, None], ia, ix, iy, iz]

    L = wp.shape[1]
    keep = [torch.zeros(n, dtype=torch.long, device=dev)]
    i = keep[0]
    S = 12
    fr = torch.linspace(0, 1, S, device=dev)
    for _ in range(L):
        js = torch.arange(L, device=dev)[None].expand(n, L)
        pi, yi = wp[ar, i], wy[ar, i]
        seg_p = pi[:, None, None] + fr[None, None, :, None] * (wp[:, :, None] - pi[:, None, None])   # (n, L, S, 3)
        seg_y = yi[:, None, None] + fr[None, None] * (wy[:, :, None] - yi[:, None, None])
        okseg = free(seg_p.reshape(n, L * S, 3), seg_y.reshape(n, L * S)).view(n, L, S)
        okseg[:, :, 0] = True
        okseg[:, :, -1] = True     # endpoints are path points (start/goal may sit on painted cells)
        okseg = okseg.all(-1) & (js > i[:, None])
        okseg[ar, (i + 1).clamp(max=L - 1)] = True                        # always allow the next point
        far = torch.where(okseg, js, -1).max(1).values
        i = torch.where(i >= L - 1, i, far)
        keep.append(i)
        if (i >= L - 1).all():
            break
    K = torch.stack(keep, 1)                                              # (n, k) waypoint indices
    kp = torch.gather(wp, 1, K[..., None].expand(-1, -1, 3))
    ky = torch.gather(wy, 1, K)

    # ---- resample to constant speed
    K_path = torch.where(ins, K_CARRY - K_INSERT, K_CARRY)
    seglen = (kp[:, 1:] - kp[:, :-1]).norm(dim=-1) + 0.05 * (ky[:, 1:] - ky[:, :-1]).abs()
    cum = torch.cat([torch.zeros(n, 1, device=dev), seglen.cumsum(1)], 1)
    total = cum[:, -1:].clamp(min=1e-6)
    Pt = torch.zeros(n, K_CARRY, 3, device=dev)
    yw = torch.zeros(n, K_CARRY, device=dev)
    tl = torch.zeros(n, K_CARRY, 2, device=dev)
    k = torch.arange(1, K_CARRY + 1, device=dev)[None].float()
    s_ = (k / K_path[:, None]).clamp(max=1.0)
    s_ = 3 * s_ ** 2 - 2 * s_ ** 3                                        # ease in/out
    target = s_ * total
    idx = torch.searchsorted(cum.contiguous(), target.contiguous()).clamp(1, cum.shape[1] - 1)
    c0, c1 = torch.gather(cum, 1, idx - 1), torch.gather(cum, 1, idx)
    w = ((target - c0) / (c1 - c0).clamp(min=1e-9)).clamp(0, 1)
    p0, p1 = torch.gather(kp, 1, (idx - 1)[..., None].expand(-1, -1, 3)), torch.gather(kp, 1, idx[..., None].expand(-1, -1, 3))
    Pt = p0 + w[..., None] * (p1 - p0)
    y0_, y1_ = torch.gather(ky, 1, idx - 1), torch.gather(ky, 1, idx)
    yw = y0_ + w * (y1_ - y0_)

    # ---- insertion: tilt to the cup axis while sliding along it into the cup
    if ins.any():
        tilt_cup = torch.stack([-axis[:, 1], axis[:, 0]], -1)
        tilt_cup = tilt_cup / tilt_cup.norm(dim=-1, keepdim=True).clamp(min=1e-6) * torch.acos(axis[:, 2].clamp(-1, 1))[:, None]
        for j in range(K_INSERT):
            kk = K_CARRY - K_INSERT + j
            f = (j + 1) / K_INSERT
            tt = tilt_cup * min(1.0, 2 * f)
            R = tcp_rotation(yw[:, K_CARRY - K_INSERT - 1], tt)
            obj_c = pre_obj + (end_obj - pre_obj) * (3 * f ** 2 - 2 * f ** 3)
            tcp_p = obj_c - (R @ rel_p[..., None])[..., 0]
            Pt[ins, kk] = tcp_p[ins]
            yw[ins, kk] = yw[ins, K_CARRY - K_INSERT - 1]
            tl[ins, kk] = tt[ins]

    # ---- exact proxy check (same as plan_carry)
    with torch.no_grad():
        proxy = Proxy(u)
        rob_pts = torch.cat([robot_points(dev)[None].expand(n, -1, -1), finger_points(grip_w, dev)], 1)
        R = tcp_rotation(yw.reshape(-1), tl.reshape(-1, 2)).view(n, K_CARRY, 3, 3)
        obj_pts = (obj_in_tcp[:, None] @ R.transpose(-1, -2)) + Pt[:, :, None]
        rb_pts = (rob_pts[:, None] @ R.transpose(-1, -2)) + Pt[:, :, None]
        coll = proxy.penalty(obj_pts, 0.0, True) + proxy.penalty(rb_pts, 0.0, False)
    coll = torch.where(ok, coll, torch.full_like(coll, INF))
    return Pt, yw, tl, coll
