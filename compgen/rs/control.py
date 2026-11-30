"""Task-space control for WorkcellAssembly: a differential-IK controller (as in
Isaac Lab's DifferentialIKController) that turns an absolute tool-pose target
into a joint-position target, one damped-least-squares update per control step
from the previous joint target, with a null-space pull toward the home posture.

It is deterministic, so a planner that tracks a tool path with the same
controller knows the exact joint path (and arm posture) that execution will
command. The expert and the learned policies both act through it.
"""
import copy

import mujoco
import numpy as np

ARM = np.arange(7)
Q_HOME = np.array([0.4, 0.19634954, 0.0, -2.61799388, 0.0, 2.94159265, 0.78539816])
IK_ITERS = 4
DAMPING = 1e-4
NULL_GAIN = 0.1


def rot_err(R_goal, R):
    """Axis-angle vector rotating R onto R_goal (world frame)."""
    E = R_goal @ R.T
    w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
    s, c = np.linalg.norm(w), (np.trace(E) - 1) / 2
    ang = np.arctan2(s, c)
    return w / s * ang if s > 1e-9 else np.zeros(3)


def rot6d(R):
    return np.concatenate([R[:, 0], R[:, 1]])


def from_rot6d(r):
    a = r[:3] / np.linalg.norm(r[:3])
    b = r[3:] - a * (a @ r[3:])
    b /= np.linalg.norm(b)
    return np.stack([a, b, np.cross(a, b)], 1)


class DiffIK:
    """Kinematics of the robot in a private copy of a scene model."""

    def __init__(self, model, site):
        self.m = copy.copy(model)
        self.d = mujoco.MjData(self.m)
        self.site = site
        self.lo, self.hi = self.m.jnt_range[:7, 0].copy(), self.m.jnt_range[:7, 1].copy()
        self.jp, self.jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))

    def fk(self, q):
        self.d.qpos[ARM] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def step(self, q, pos, R):
        """One controller update: joint target for tool target (pos, R) from the previous target q."""
        q = q.copy()
        for _ in range(IK_ITERS):
            p, Rc = self.fk(q)
            e = np.r_[pos - p, rot_err(R, Rc)]
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.site)
            J = np.r_[self.jp[:, ARM], self.jr[:, ARM]]
            JJt = J @ J.T + DAMPING * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)
            N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
            q = np.clip(q + dq + NULL_GAIN * N @ (Q_HOME - q), self.lo, self.hi)
        return q

    def track(self, q, poses):
        """Joint targets for a sequence of tool poses, starting from joint target q."""
        out = []
        for p, R in poses:
            q = self.step(q, p, R)
            out.append(q)
        return out


class TaskController:
    """Acts on the env with absolute tool-pose targets: pose -> DiffIK -> joint-position target."""

    def __init__(self, env):
        self.env = env
        self.reset()

    def reset(self):
        """Call after env.reset() (the scene model is rebuilt on every reset)."""
        env = self.env
        self.ik = DiffIK(env.sim.model._model, env.robots[0].eef_site_id["right"])
        self.q = env.sim.data.qpos[:7].copy()

    def act(self, pos, R, grip):
        self.q = self.ik.step(self.q, pos, R)
        self.env.step(np.r_[self.q, grip])
