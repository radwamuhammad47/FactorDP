"""Scripted expert for WorkcellAssembly: a planned approach to a top-down handle
grasp, a planned transit carrying the nut, a closed-loop alignment above the
peg and a straight insertion along the peg axis.

The robot acts through the task-space controller (compgen.rs.control): every
action is an absolute tool pose that a differential-IK step turns into a joint
target, exactly as for the learned policies. Free-space motions are planned in
task space by compgen.rs.motion.TaskPlanner, which tracks each candidate path
with the same controller and checks every tracked configuration with MuJoCo
(real robot geometry, the carried nut, fixtures with a margin, the gantry), so
every constraint is a hard feasibility rule rather than a cost term, and the
checked arm postures are the executed ones. The goal configuration must also
leave a collision-free insertion. If an episode still fails, it is re-run with
a different planner seed and the other grasp side.

  env = make_env(); info, rec = run_expert(env, "OGY", seed=0)
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from robosuite.controllers import load_composite_controller_config

from .control import TaskController, rot6d, rot_err
from .env import CONTACT_EPS, PEG_H, TABLE_Z, WorkcellAssembly
from .motion import TaskPlanner

STEP_POS, STEP_ROT = 0.008, 0.05       # max tool motion per control step (m, rad)
INSERT_STEP = 0.003
PRE_INSERT = 0.045                     # nut centre above the peg top before the insertion
OPEN, CLOSE = -1.0, 1.0
KP = 150


def make_env(**kw):
    cfg = load_composite_controller_config(controller="BASIC", robot="Panda")
    grip = cfg["body_parts"]["right"]["gripper"]
    cfg["body_parts"]["right"] = {"type": "JOINT_POSITION", "input_type": "absolute", "kp": KP,
                                  "damping_ratio": 1, "impedance_mode": "fixed", "input_max": 4, "input_min": -4,
                                  "output_max": 4, "output_min": -4, "qpos_limits": None, "interpolation": None,
                                  "ramp_ratio": 0.2, "gripper": grip}
    return WorkcellAssembly(controller_configs=cfg, **kw)


def topdown(yaw):
    """Tool rotation with the approach axis pointing down and the finger axis at `yaw`."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0], [s, -c, 0], [0, 0, -1.0]])


def tool_pose(env):
    sid = env.robots[0].eef_site_id["right"]
    return env.sim.data.site_xpos[sid].copy(), env.sim.data.site_xmat[sid].reshape(3, 3).copy()


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def densify(waypoints, step_pos=STEP_POS, step_rot=STEP_ROT):
    out = [waypoints[0]]
    for (p0, R0), (p1, R1) in zip(waypoints[:-1], waypoints[1:]):
        ang = np.linalg.norm(rot_err(R1, R0))
        k = int(max(1, np.ceil(max(np.linalg.norm(p1 - p0) / step_pos, ang / step_rot))))
        sl = Slerp([0, 1], Rotation.from_matrix(np.stack([R0, R1])))
        for s in np.linspace(0, 1, k + 1)[1:]:
            out.append((p0 + s * (p1 - p0), sl([s]).as_matrix()[0]))
    return out


class Recorder:
    """Acts through the task-space controller and records, before every action, the simulator state
    and the live policy observation; actions are (tool position, tool rot6d, gripper)."""

    def __init__(self, env):
        from .obs import scene_obs
        self.env, self.ctl = env, TaskController(env)
        self.base = scene_obs(env)
        self.actions, self.states, self.obs = [], [], []
        self.target = tool_pose(env)            # last commanded tool pose
        self.hit = False

    def step(self, pos, R, grip):
        from .obs import step_obs
        self.states.append(self.env.sim.get_state().flatten())
        self.obs.append(step_obs(self.env, self.base, len(self.actions)))
        self.actions.append(np.r_[pos, rot6d(R), grip].astype(np.float32))
        self.ctl.act(pos, R, grip)
        self.target = (pos, R)
        self.hit |= self.env.viol["contact"] > CONTACT_EPS

    def go(self, waypoints, grip, **kw):
        for p, R in densify(waypoints, **kw)[1:]:
            self.step(p, R, grip)

    def hold(self, grip, n):
        for _ in range(n):
            self.step(*self.target, grip)


def insertion_goals(env, T_tool_nut):
    """Pre-insertion tool poses: nut centred above the peg top on its axis, handle toward one of the
    four peg faces (only the key direction when Y is active), cheapest wrist rotation first."""
    Rp = env.peg_rotation().as_matrix()
    base = np.array([*env.p["peg_xy"], TABLE_Z])
    Rt, tt = T_tool_nut
    ks = [env.p["key_yaw"] - env.p["peg_yaw"]] if "Y" in env.combo else [k * np.pi / 2 for k in range(4)]
    _, Rnow = tool_pose(env)
    goals = []
    for k in ks:
        Rn = Rp @ Rotation.from_rotvec([0, 0, k]).as_matrix()
        Rtool = Rn @ Rt.T
        goals.append((base + Rp[:, 2] * (PEG_H + PRE_INSERT) - Rtool @ tt, Rtool))
    goals.sort(key=lambda g: np.linalg.norm(rot_err(g[1], Rnow)))
    return goals, Rp[:, 2]


def insertion_depth(env):
    return PEG_H + PRE_INSERT - 0.012 + (0.0 if "F" in env.combo else 0.012)


def insertion_check(env, ctl, T_tool_nut, axis):
    """goal_ok test: from a pre-insertion joint target, the tracked insertion and retreat are collision-free."""
    tp = TaskPlanner(env, ctl.ik, densify, attach=T_tool_nut, ignore_seat=True)
    depth = insertion_depth(env)

    def ok(qg):
        pe, Re = tp.dik.fk(qg)
        seat = pe - axis * depth
        q = tp.track_valid(qg, [(pe, Re), (seat, Re)])
        if q is None:
            return False
        return tp.track_valid(q[-1], [(seat, Re), (seat + axis * 0.08, Re)]) is not None
    return ok


def align(env, rec, nut_goal, iters=2, settle=6):
    """Closed-loop correction at the pre-insertion pose: re-measure the nut in the hand and move the
    tool so the nut sits on the peg axis with the planned orientation. Returns the final tool target."""
    pn_goal, Rn_goal = nut_goal
    for _ in range(iters):
        pt, Rt = tool_pose(env)
        pn, Rn = env.nut_pose()
        R_tn, t_tn = Rt.T @ Rn, Rt.T @ (pn - pt)              # nut in the tool frame, now
        Re_new = Rn_goal @ R_tn.T
        pe_new = pn_goal - Re_new @ t_tn
        rec.go([rec.target, (pe_new, Re_new)], CLOSE, step_pos=0.003)
        rec.hold(CLOSE, settle)
    return rec.target


def run_expert(env, combo, seed, retries=3, settle=8):
    """Runs one episode, re-running with another planner seed and the other grasp side if it fails.
    Returns (info, Recorder) of the last attempt."""
    for attempt in range(retries + 1):
        info, rec = _attempt(env, combo, seed, 1000 * attempt + seed, attempt % 2, settle)
        if info["success"]:
            break
    info["attempts"] = attempt + 1
    return info, rec


def _attempt(env, combo, seed, plan_seed, flip, settle):
    env.set_task(combo, seed)
    env.reset()
    rec = Recorder(env)
    fail = lambda r: ({"success": False, "reason": r}, rec)
    ctl = rec.ctl
    _, R0 = tool_pose(env)
    _, Rn = env.nut_pose()
    h_dir = np.arctan2(Rn[1, 0], Rn[0, 0])
    cands = sorted([wrap(h_dir + np.pi / 2), wrap(h_dir - np.pi / 2)],
                   key=lambda y: abs(wrap(y - np.arctan2(R0[1, 0], R0[0, 0]))))
    gy = cands[flip]
    h = env.handle_pos()
    Rg = topdown(gy)
    above = np.array([h[0], h[1], TABLE_Z + 0.10])
    # approach: planned with the nut as an obstacle
    tp = TaskPlanner(env, ctl.ik, densify, seed=plan_seed)
    path = tp.plan(ctl.q, rec.target, [(above, Rg)])
    if path is None:
        return fail("no_approach")
    rec.go(path, OPEN)
    grasp = np.array([h[0], h[1], TABLE_Z + 0.012])
    rec.go([rec.target, (grasp, Rg)], OPEN, step_pos=0.006)
    rec.hold(OPEN, settle)
    rec.hold(CLOSE, 10)
    rec.go([rec.target, (grasp + [0, 0, 0.03], Rg)], CLOSE, step_pos=0.005)
    rec.hold(CLOSE, 4)
    # transit: planned with the nut attached as measured after the lift
    pt, Rt = tool_pose(env)
    pn, Rn = env.nut_pose()
    T = (Rt.T @ Rn, Rt.T @ (pn - pt))
    goals, axis = insertion_goals(env, T)
    tpc = TaskPlanner(env, ctl.ik, densify, attach=T, seed=plan_seed + 1)
    path = tpc.plan(ctl.q, rec.target, goals, goal_ok=insertion_check(env, ctl, T, axis))
    if path is None:
        return fail("no_transit")
    rec.go(path, CLOSE)
    rec.hold(CLOSE, settle)
    pe, Re = rec.target
    pe, Re = align(env, rec, (pe + Re @ T[1], Re @ T[0]))
    # straight insertion along the axis; F: slower and without pressing past the seat
    force = "F" in env.combo
    seat = pe - axis * insertion_depth(env)
    rec.go([rec.target, (seat, Re)], CLOSE, step_pos=INSERT_STEP * (0.5 if force else 1.0))
    rec.hold(CLOSE, 4)
    rec.hold(OPEN, 8)
    rec.go([rec.target, (seat + axis * 0.08, Re)], OPEN, step_pos=0.008)
    rec.hold(OPEN, 4)
    info = env.evaluate()
    info["steps"] = len(rec.actions)
    return info, rec
