"""Expert for ConstrainedCarry-v1: a scripted top-down pick (identical for every
constraint set), then a batched trajectory optimisation of the carry and place
on a kinematic proxy (object rigidly attached to the TCP + hand/finger/wrist
boxes), executed with the pd_ee_pose controller. Demonstrations are kept only if
the physics simulator reports success."""
import math

import torch

from mani_skill.utils.geometry.rotation_conversions import (
    axis_angle_to_matrix, matrix_to_euler_angles, quaternion_to_matrix)

from .ik import BatchIK
from .env import (CUP_DEPTH, CUP_IN, CUP_T, GAP, GRIP_DEPTH, LOW_HALF, PILLAR_HALF, SHORT,
                  WALL_HALF, tcp_rotation)

K_CARRY = 90
N_RELEASE = 6
N_RETREAT = 6
HOVER = 0.03
OPEN, CLOSE = 1.0, -1.0


def wrap_half_pi(a):
    return (a + math.pi / 2) % math.pi - math.pi / 2


_IK = {}


def get_ik(u):
    if id(u) not in _IK:
        _IK[id(u)] = BatchIK(u)
    return _IK[id(u)]


def pose_action(env, pos, yaw, tilt, grip):
    """TCP pose target -> pd_joint_pos action through the shared batched IK."""
    u = env.unwrapped
    q = get_ik(u).solve(pos, tcp_rotation(yaw, tilt))
    g = torch.full((pos.shape[0], 1), grip, device=pos.device) if isinstance(grip, float) else grip[:, None]
    return torch.cat([q, g], -1)


def tcp_state(env):
    """Current TCP as (pos, yaw, tilt) in the parameterisation of tcp_rotation."""
    R = quaternion_to_matrix(env.agent.tcp.pose.q)
    yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
    return env.agent.tcp.pose.p.clone(), yaw, torch.zeros(R.shape[0], 2, device=R.device)


def run_segment(env, p0, y0, p1, y1, steps, grip, t0=None, t1=None):
    n = p0.shape[0]
    t0 = torch.zeros(n, 2, device=p0.device) if t0 is None else t0
    t1 = t0 if t1 is None else t1
    for k in range(1, steps + 1):
        s = k / steps
        s = 3 * s ** 2 - 2 * s ** 3
        env.step(pose_action(env, p0 + s * (p1 - p0), y0 + s * (y1 - y0), t0 + s * (t1 - t0), grip))


def scripted_pick(env):
    """Grasp across the object's shorter horizontal axis and lift to hover height.
    Returns the grasp yaw. Fixtures are parked during this phase."""
    u = env.unwrapped
    n = u.num_envs
    half = u.obj_half
    yaw_obj = u.obj_yaw()
    yaw = wrap_half_pi(torch.where(half[:, 1] <= half[:, 0], yaw_obj, yaw_obj + math.pi / 2))
    p_obj = u.obj.pose.p
    top = p_obj[:, 2] + half[:, 2]
    p_cur, y_cur, _ = tcp_state(u)
    get_ik(u).reset(u)
    above = torch.cat([p_obj[:, :2], (top + 0.08)[:, None]], -1)
    grasp = torch.cat([p_obj[:, :2], (top - GRIP_DEPTH)[:, None]], -1)
    hover = grasp + torch.tensor([0, 0, HOVER + 0.002], device=grasp.device)
    run_segment(env, p_cur, torch.zeros(n, device=u.device), above, yaw, 30, OPEN)
    run_segment(env, above, yaw, grasp, yaw, 20, OPEN)
    for _ in range(8):
        env.step(pose_action(u, grasp, yaw, torch.zeros(n, 2, device=u.device), CLOSE))
    run_segment(env, grasp, yaw, hover, yaw, 12, CLOSE)
    for _ in range(4):
        env.step(pose_action(u, hover, yaw, torch.zeros(n, 2, device=u.device), CLOSE))
    return yaw


# ------------------------------------------------------------------ proxy
def _box_points(half, n_per_axis=3):
    g = torch.linspace(-1, 1, n_per_axis)
    pts = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    on_surface = (pts.abs() == 1).any(-1)
    return pts[on_surface] * torch.tensor(half)


def robot_points(device):
    """Collision proxy points in the TCP frame (local z points out of the fingertips)."""
    hand = _box_points([0.035, 0.105, 0.05]) + torch.tensor([0, 0, -0.083])
    wrist = _box_points([0.09, 0.09, 0.03]) + torch.tensor([0, 0, -0.13])
    # link6 rotates relative to the TCP with yaw, so use a conservative square footprint
    forearm = _box_points([0.11, 0.11, 0.07]) + torch.tensor([0, 0, -0.225])
    return torch.cat([hand, wrist, forearm]).to(device)


def finger_points(width, device):
    f = _box_points([0.012, 0.006, 0.02]) + torch.tensor([0, 0, -0.012])
    off = torch.zeros(width.shape[0], 1, 3, device=device)
    off[:, 0, 1] = width + 0.006
    f = f.to(device)[None]
    return torch.cat([f + off, f - off], 1)          # (n, P, 3)


def box_sdf(p, center, R, half):
    """p (n, P, 3); center (n, 3); R (n, 3, 3); half (3,) or (n, 3)."""
    local = (p - center[:, None]) @ R
    half = half if half.dim() == 2 else half[None].expand(p.shape[0], 3)
    q = local.abs() - half[:, None]
    return q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)


class Proxy:
    """Fixture boxes for every env, built from the env's stored fixture poses."""

    def __init__(self, u):
        dev = u.device
        n = u.num_envs
        I3 = torch.eye(3, device=dev).expand(n, 3, 3)
        self.boxes = []  # (name, center, R, half, applies_to_object)
        fp = u.fix_pose
        self.boxes.append(("O", fp["O"][:, :3], I3, torch.tensor(PILLAR_HALF, device=dev), True))
        self.boxes.append(("L", fp["L"][:, :3], I3, torch.tensor(LOW_HALF, device=dev), True))
        off = GAP / 2 + WALL_HALF[0]
        for sgn in (-1, 1):
            c = fp["G"][:, :3] + torch.tensor([sgn * off, 0, 0], device=dev)
            self.boxes.append(("G", c, I3, torch.tensor(WALL_HALF, device=dev), True))
        Rc = quaternion_to_matrix(fp["I"][:, 3:])
        w = CUP_IN + CUP_T
        for c_local, h, obj in [((w, 0, CUP_DEPTH / 2), (CUP_T, w + CUP_T, CUP_DEPTH / 2), True),
                                ((-w, 0, CUP_DEPTH / 2), (CUP_T, w + CUP_T, CUP_DEPTH / 2), True),
                                ((0, w, CUP_DEPTH / 2), (w + CUP_T, CUP_T, CUP_DEPTH / 2), True),
                                ((0, -w, CUP_DEPTH / 2), (w + CUP_T, CUP_T, CUP_DEPTH / 2), True),
                                ((0, 0, -CUP_T), (w + CUP_T, w + CUP_T, CUP_T), False)]:
            c = fp["I"][:, :3] + (Rc @ torch.tensor(c_local, device=dev).float())
            self.boxes.append(("I", c, Rc, torch.tensor(h, device=dev).float(), obj))
        self.active = {k: u.cmask[:, SHORT.index(k)] for k in "OLGI"}

    def penalty(self, pts, margin, is_object):
        """Sum over fixture boxes of squared margin violations; pts (n, T, P, 3)."""
        n, T, P, _ = pts.shape
        flat = pts.reshape(n, T * P, 3)
        total = 0.0
        for name, c, R, h, obj_ok in self.boxes:
            if is_object and not obj_ok:
                continue
            d = box_sdf(flat, c, R, h).view(n, T, P)
            total = total + self.active[name] * (torch.relu(margin - d) ** 2).sum((-1, -2))
        return total


# ------------------------------------------------------------- optimiser
def plan_carry(u, yaw_grasp, iters=1500):
    dev = u.device
    n = u.num_envs
    m = u.cmask
    K = K_CARRY
    p_tcp = u.agent.tcp.pose.p.clone()
    R_tcp = quaternion_to_matrix(u.agent.tcp.pose.q)
    R_obj = quaternion_to_matrix(u.obj.pose.q)
    # object pose relative to the TCP (rigid attachment assumption)
    rel_R = R_tcp.transpose(1, 2) @ R_obj
    rel_p = (R_tcp.transpose(1, 2) @ (u.obj.pose.p - p_tcp)[..., None])[..., 0]
    half = u.obj_half
    s = torch.tensor([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                      if (i, j, k) != (0, 0, 0)], device=dev).float()
    obj_local = s[None] * half[:, None]                                  # (n, 26, 3)
    obj_in_tcp = obj_local @ rel_R.transpose(1, 2) + rel_p[:, None]      # (n, 26, 3)
    rob_pts = robot_points(dev)[None].expand(n, -1, -1)
    grip_w = torch.minimum(half[:, 0], half[:, 1])
    rob_pts = torch.cat([rob_pts, finger_points(grip_w, dev)], 1)
    proxy = Proxy(u)
    # yaw of object relative to TCP yaw
    yaw_off = torch.atan2(R_obj[:, 1, 0], R_obj[:, 0, 0]) - yaw_grasp

    goal = u.goal_xy
    axis = u.cparams[:, 3, :3]
    cup_floor = u.cup_floor
    tilt_cup = torch.stack([-axis[:, 1], axis[:, 0]], -1)  # rotation vector whose z-axis image is `axis`
    tilt_cup = tilt_cup / tilt_cup.norm(dim=-1, keepdim=True).clamp(min=1e-6) * torch.acos(axis[:, 2].clamp(-1, 1))[:, None]
    yaw_t = u.yaw_target
    # pick the yaw target equivalent (mod pi) closest to the current object yaw
    obj_yaw0 = yaw_grasp + yaw_off
    yaw_goal_obj = obj_yaw0 + wrap_half_pi(yaw_t - obj_yaw0)
    yaw_goal_tcp = torch.where(m[:, 4] > 0, yaw_goal_obj - yaw_off, yaw_grasp)

    # end TCP pose: object resting on table at goal, or seated in the cup
    hz = half[:, 2]
    end_obj = torch.where(m[:, 3:4] > 0, cup_floor + axis * (hz[:, None] + 0.004),
                          torch.cat([goal, (hz + 0.003)[:, None]], -1))
    end_tilt = torch.where(m[:, 3:4] > 0, tilt_cup, torch.zeros_like(tilt_cup))

    # initialisation: straight line at hover height
    sgrid = torch.linspace(1.0 / K, 1.0, K, device=dev)
    end_tcp_guess = end_obj - (rel_p[:, 2:3] * 0 + (u.obj.pose.p - p_tcp))
    P = p_tcp[:, None] + sgrid[None, :, None] * (end_tcp_guess - p_tcp)[:, None]
    # break the symmetry around the pillar: bulge the initial path towards the side with more room
    pil = u.fix_pose["O"][:, :2]
    side = torch.sign(P[:, :, 0].mean(1) - pil[:, 0] + 1e-4)
    bump = torch.exp(-((P[:, :, 1] - pil[:, None, 1]) / 0.13) ** 2) * 0.12
    P = P + (m[:, 0] * side)[:, None, None] * bump[..., None] * torch.tensor([1.0, 0, 0], device=dev)
    yaw = yaw_grasp[:, None] + sgrid[None] * (yaw_goal_tcp - yaw_grasp)[:, None]
    tilt = sgrid[None, :, None] * end_tilt[:, None]
    X = torch.cat([P, yaw[..., None], tilt], -1).clone().requires_grad_(True)
    x0 = torch.cat([p_tcp, yaw_grasp[:, None], torch.zeros(n, 2, device=dev)], -1)

    def unpack(X):
        full = torch.cat([x0[:, None], X], 1)
        return full, full[..., :3], full[..., 3], full[..., 4:6]

    gate_xy = u.cparams[:, 2, :2]
    k_app = 18
    opt = torch.optim.Adam([X], lr=0.004)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=2e-4)
    for it in range(iters):
        full, Pt, yw, tl = unpack(X)
        R = tcp_rotation(yw.reshape(-1), tl.reshape(-1, 2)).view(n, K + 1, 3, 3)
        obj_pts = (obj_in_tcp[:, None] @ R.transpose(-1, -2)) + Pt[:, :, None]   # (n, K+1, 26, 3)
        rb_pts = (rob_pts[:, None] @ R.transpose(-1, -2)) + Pt[:, :, None]
        obj_c = (rel_p[:, None, None] @ R.transpose(-1, -2))[:, :, 0] + Pt
        bottom = obj_pts[..., 2].min(-1).values

        v = full[:, 1:] - full[:, :-1]
        a = v[:, 1:] - v[:, :-1]
        w = torch.tensor([1.0, 1.0, 1.0, 0.02, 0.05, 0.05], device=dev)
        c = 30 * (v ** 2 * w).sum((-1, -2)) + 300 * (a ** 2 * w).sum((-1, -2))
        c = c + 3e4 * (torch.relu(v[..., :3].norm(dim=-1) - 0.011) ** 2).sum(-1)
        c = c + 3e3 * (torch.relu(v[..., 3].abs() - 0.05) ** 2).sum(-1)
        c = c + 3e3 * (torch.relu(v[..., 4:].norm(dim=-1) - 0.03) ** 2).sum(-1)
        # endpoint
        c = c + 3e3 * ((obj_c[:, -1] - end_obj) ** 2).sum(-1) + 300 * ((tl[:, -1] - end_tilt) ** 2).sum(-1)
        c = c + 3e3 * ((obj_c[:, -4:] - end_obj[:, None]) ** 2).sum((-1, -2))
        # table and default low hover
        c = c + 1e4 * (torch.relu(0.0 - bottom) ** 2).sum(-1)
        c = c + 1e4 * (torch.relu(0.004 - rb_pts[..., 2]) ** 2).sum((-1, -2))
        c = c + 5 * ((bottom[:, 5:-12] - HOVER) ** 2).sum(-1) * (1 - m[:, 5])
        # fixtures
        c = c + 3e4 * proxy.penalty(obj_pts[:, 1:], 0.012, True)
        c = c + 3e4 * proxy.penalty(rb_pts[:, 1:], 0.012, False)
        # gate: cross the wall line inside the gap and below the wall top
        near = torch.exp(-((obj_c[..., 1] - gate_xy[:, None, 1]) / 0.02) ** 2)
        c = c + m[:, 2] * 3e3 * (near * ((obj_c[..., 0] - gate_xy[:, None, 0]) ** 2 + torch.relu(bottom - 0.05) ** 2)).sum(-1)
        # insertion: final approach along the cup axis, tilted like the cup
        rel = obj_c[:, -k_app:] - end_obj[:, None]
        along = (rel * axis[:, None]).sum(-1)
        lat = rel - along[..., None] * axis[:, None]
        app = (lat ** 2).sum((-1, -2)) + (torch.relu(-along) ** 2).sum(-1) + 0.1 * ((tl[:, -k_app:] - end_tilt[:, None]) ** 2).sum((-1, -2))
        c = c + m[:, 3] * 3e3 * app
        # yaw alignment
        c = c + m[:, 4] * 300 * (1 - torch.cos(2 * (yw[:, -1] + yaw_off - yaw_t)))
        # slide: object bottom on the table after a short touch-down
        c = c + m[:, 5] * 1e4 * (torch.relu(bottom[:, 8:] - 0.001) ** 2).sum(-1)
        opt.zero_grad()
        c.sum().backward()
        opt.step()
        sched.step()
    full, Pt, yw, tl = unpack(X.detach())
    with torch.no_grad():
        R = tcp_rotation(yw.reshape(-1), tl.reshape(-1, 2)).view(n, K + 1, 3, 3)
        obj_pts = (obj_in_tcp[:, None] @ R.transpose(-1, -2)) + Pt[:, :, None]
        rb_pts = (rob_pts[:, None] @ R.transpose(-1, -2)) + Pt[:, :, None]
        coll = proxy.penalty(obj_pts[:, 1:], 0.0, True) + proxy.penalty(rb_pts[:, 1:], 0.0, False)
    return Pt[:, 1:], yw[:, 1:], tl[:, 1:], coll


def execute_carry(env, Pt, yw, tl, record=None):
    """Run the planned carry, release, retreat. `record` gets (obs, action) per step."""
    u = env.unwrapped
    K = Pt.shape[1]
    steps = []
    for k in range(K):
        steps.append((Pt[:, k], yw[:, k], tl[:, k], CLOSE))
    p_end, y_end, t_end = Pt[:, -1], yw[:, -1], tl[:, -1]
    for _ in range(N_RELEASE):
        steps.append((p_end, y_end, t_end, OPEN))
    R = tcp_rotation(y_end, t_end)
    back = -R[:, :, 2]                       # retreat opposite to the approach direction
    for j in range(1, N_RETREAT + 1):
        steps.append((p_end + back * 0.012 * j, y_end, t_end, OPEN))
    info = None
    for p, y, t, g in steps:
        act_repr = torch.cat([p, y[:, None], t, torch.full_like(y[:, None], g)], -1)
        _, _, _, _, info = env.step(pose_action(u, p, y, t, g))
        if record is not None:
            record(None, act_repr)
    return info
