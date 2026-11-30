"""Collision-aware motion planning for the WorkcellAssembly expert. Validity is
checked by MuJoCo itself on a copy of the scene model, with the real robot
geometry, the carried nut attached to the tool, a clearance margin on the
fixtures, and the gantry height limit.

MotionPlanner plans in joint space (IK + RRT-Connect). TaskPlanner plans tool
paths in task space and tracks every edge with the differential-IK controller
that executes them (compgen.rs.control), so the checked joint path is exactly
the commanded one.
"""
import copy

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .env import TABLE_Z, Z_CEIL

ARM = np.arange(7)
ARM_MARGIN = 0.02


def rot_err(R_goal, R):
    """Axis-angle vector rotating R onto R_goal (world frame)."""
    E = R_goal @ R.T
    w = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / 2
    s, c = np.linalg.norm(w), (np.trace(E) - 1) / 2
    ang = np.arctan2(s, c)
    return w / s * ang if s > 1e-9 else np.zeros(3)


class MotionPlanner:
    def __init__(self, env, attach=None, margin=0.012, seed=0, ignore_seat=False):
        """attach: (R, t) of the nut in the tool frame when carrying it; otherwise the nut is an obstacle.
        ignore_seat: drop the peg and table from the obstacles (for checking the insertion itself)."""
        src = env.sim.model._model
        self.m = copy.copy(src)
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = env.sim.data.qpos
        mujoco.mj_kinematics(self.m, self.d)
        r = env.robots[0]
        self.site = r.eef_site_id["right"]
        self.lo, self.hi = self.m.jnt_range[:7, 0].copy(), self.m.jnt_range[:7, 1].copy()
        self.nut_adr = env.sim.model.get_joint_qpos_addr(env.nut.joints[0])[0]
        self.attach = attach
        name = lambda g: self.m.geom(g).name
        fixtures = set(env.path_geoms) | set(env.peg_geoms)
        fixtures |= {g for g in range(self.m.ngeom) if name(g) == "table_collision"}
        self.robot = set(env.robot_geoms)
        self.nut = set(env.nut_geoms)
        if ignore_seat:
            fixtures -= set(env.seat_geoms)
        if attach is None:
            fixtures |= self.nut
            self.movers = self.robot
        else:
            self.movers = self.robot | self.nut
        self.fixtures = fixtures
        self.fingers = set(env.finger_geoms)
        for g in fixtures:
            self.m.geom_margin[g] = margin
        # the forearm and wrist links lag the commanded path most under joint-position tracking
        for g in self.robot:
            if any(k in self.m.geom(g).name for k in ("link4", "link5", "link6", "link7")):
                self.m.geom_margin[g] = ARM_MARGIN
        self.rng = np.random.default_rng(seed)
        self.checks = 0

    # ---------------------------------------------------------- kinematics
    def fk(self, q):
        self.d.qpos[ARM] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def _place_nut(self):
        R, t = self.attach
        p, Rt = self.d.site_xpos[self.site], self.d.site_xmat[self.site].reshape(3, 3)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (Rt @ R).ravel())
        self.d.qpos[self.nut_adr:self.nut_adr + 3] = p + Rt @ t
        self.d.qpos[self.nut_adr + 3:self.nut_adr + 7] = q

    def valid(self, q):
        self.checks += 1
        self.d.qpos[ARM] = q
        mujoco.mj_kinematics(self.m, self.d)
        if self.d.site_xpos[self.site][2] > TABLE_Z + Z_CEIL + 0.01:
            return False
        if self.attach is not None:
            self._place_nut()
        mujoco.mj_fwdPosition(self.m, self.d)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            a, b = c.geom1, c.geom2
            if (a in self.fixtures and b in self.movers) or (b in self.fixtures and a in self.movers):
                return False
        return True

    def edge_valid(self, qa, qb, res=0.03):
        n = int(np.ceil(np.abs(qb - qa).max() / res))
        return all(self.valid(qa + (qb - qa) * s) for s in np.linspace(0, 1, n + 1)[1:])

    def ik(self, pos, R, q0, iters=200, tol=(1e-3, 1e-2)):
        q = q0.copy()
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, Rc = self.fk(q)
            e = np.r_[pos - p, rot_err(R, Rc)]
            if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1]:
                return q
            mujoco.mj_comPos(self.m, self.d)
            mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.r_[jp[:, ARM], jr[:, ARM]]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            # pull toward the seed in the null space to keep the elbow posture
            N = np.eye(7) - np.linalg.pinv(J) @ J
            q = np.clip(q + dq + 0.05 * N @ (q0 - q), self.lo, self.hi)
        return None

    def ik_valid(self, pos, R, q0, tries=6):
        for k in range(tries):
            seed = q0 if k == 0 else np.clip(q0 + self.rng.normal(0, 0.3, 7), self.lo, self.hi)
            q = self.ik(pos, R, seed)
            if q is not None and self.valid(q):
                return q
        return None

    # ---------------------------------------------------------- planning
    def rrt_connect(self, qs, qg, iters=8000, step=0.15):
        if self.edge_valid(qs, qg):
            return [qs, qg]
        trees = [([qs], [-1]), ([qg], [-1])]
        for it in range(iters):
            qr = self.rng.uniform(self.lo, self.hi) if self.rng.random() > 0.1 else trees[1][0][0]
            a, b = trees[it % 2], trees[(it + 1) % 2]
            new = self._extend(a, qr, step)
            if new is None:
                continue
            # greedily connect the other tree to the new node
            while True:
                nb = self._extend(b, a[0][new], step)
                if nb is None:
                    break
                if np.abs(b[0][nb] - a[0][new]).max() < 1e-9:
                    pa, pb = self._trace(a, new), self._trace(b, nb)
                    path = pa[::-1] + pb[1:]
                    return path if it % 2 == 0 else path[::-1]
        return None

    def _extend(self, tree, q, step):
        nodes, parents = tree
        i = int(np.argmin([np.abs(n - q).max() for n in nodes]))
        d = q - nodes[i]
        dist = np.abs(d).max()
        qn = q if dist <= step else nodes[i] + d * (step / dist)
        if not self.edge_valid(nodes[i], qn):
            return None
        nodes.append(qn)
        parents.append(i)
        return len(nodes) - 1

    @staticmethod
    def _trace(tree, i):
        nodes, parents = tree
        out = []
        while i != -1:
            out.append(nodes[i])
            i = parents[i]
        return out

    def shortcut(self, path, iters=120):
        path = list(path)
        for _ in range(iters):
            if len(path) < 3:
                break
            i, j = sorted(self.rng.choice(len(path), 2, replace=False))
            if j - i < 2:
                continue
            if self.edge_valid(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        return path

    def plan(self, qs, goals, goal_ok=None, tries=8, seeds=()):
        """goals: list of (pos, R) tool poses; returns a smoothed joint path to the first reachable one.
        goal_ok(q): extra test of a goal configuration (e.g. that the follow-up motion is free); IK starts
        from the given seeds, then from qs and perturbations of it (other elbow postures), until a goal passes."""
        for pos, R in goals:
            for k in range(tries + len(seeds)):
                if k < len(seeds):
                    seed = seeds[k]
                else:
                    seed = qs if k == len(seeds) else np.clip(qs + self.rng.normal(0, 0.4, 7), self.lo, self.hi)
                qg = self.ik(pos, R, seed)
                if qg is None or not self.valid(qg) or (goal_ok is not None and not goal_ok(qg)):
                    continue
                path = self.rrt_connect(qs, qg)
                if path is not None:
                    return self.shortcut(path)
        return None

    def line_valid(self, q0, poses):
        """Whether IK can track the tool poses from q0 with every configuration valid."""
        q = q0
        for p, R in poses:
            q = self.ik(p, R, q, iters=60)
            if q is None or not self.valid(q):
                return False
        return True

    def tool_path(self, qpath, max_pos=0.008, max_rot=0.05):
        """Dense tool poses along a joint path (for the operational-space controller)."""
        out = []
        for qa, qb in zip(qpath[:-1], qpath[1:]):
            pa, Ra = self.fk(qa)
            pb, Rb = self.fk(qb)
            n = int(max(1, np.ceil(max(np.linalg.norm(pb - pa) / max_pos,
                                       np.linalg.norm(rot_err(Rb, Ra)) / max_rot, np.abs(qb - qa).max() / 0.03))))
            for s in np.linspace(0, 1, n + 1)[1:]:
                out.append(self.fk(qa + (qb - qa) * s))
        return out


class TaskPlanner(MotionPlanner):
    """RRT in tool-pose space. Nodes carry the controller's joint target; an edge is the straight tool
    path between two poses, densified exactly as executed and tracked by DiffIK from the parent's
    joint target, and valid if every tracked configuration is."""

    LO = np.array([-0.30, -0.36, TABLE_Z + 0.03])
    HI = np.array([0.20, 0.36, TABLE_Z + Z_CEIL])

    def __init__(self, env, ik, densify, **kw):
        super().__init__(env, **kw)
        self.dik, self.densify = ik, densify

    def track_valid(self, q, waypoints):
        """Tracked joint targets along a tool path (list), or None if any configuration is invalid."""
        qs = self.dik.track(q, self.densify(waypoints)[1:])
        for qq in qs:
            if not self.valid(qq):
                return None
        return qs

    def plan(self, q0, pose0, goals, goal_ok=None, iters=2500, step=0.08, yaw0=None):
        """Tool waypoints from pose0 (current target, joint target q0) to one of goals (list of (p, R)), or None.
        Transit orientations are top-down with a sampled yaw; goal_ok(q) may veto a goal configuration."""
        from .expert import topdown
        nodes = [(pose0[0], pose0[1], q0, -1)]

        def try_goal(i):
            p, R, q, _ = nodes[i]
            for g in goals:
                if np.linalg.norm(g[0] - p) > 0.25:
                    continue
                qs = self.track_valid(q, [(p, R), g])
                if qs is not None and (goal_ok is None or goal_ok(qs[-1])):
                    return g
            return None

        g = try_goal(0)
        if g is not None:
            return self._shortcut([(pose0[0], pose0[1]), g], q0, goal_ok)
        for _ in range(iters):
            if self.rng.random() < 0.2:
                tp, tR = goals[self.rng.integers(len(goals))]
            else:
                tp = self.rng.uniform(self.LO, self.HI)
                tR = topdown(self.rng.uniform(-np.pi, np.pi))
            d = [np.linalg.norm(n[0] - tp) + 0.05 * np.linalg.norm(rot_err(tR, n[1])) for n in nodes]
            i = int(np.argmin(d))
            p, R, q, _ = nodes[i]
            v = tp - p
            dist = np.linalg.norm(v)
            np_ = tp if dist <= step else p + v * step / dist
            ang = np.linalg.norm(rot_err(tR, R))
            frac = min(1.0, 0.5 / max(ang, 1e-9))
            nR = tR if frac >= 1 else Slerp([0, 1], Rotation.from_matrix(np.stack([R, tR])))([frac]).as_matrix()[0]
            qs = self.track_valid(q, [(p, R), (np_, nR)])
            if qs is None:
                continue
            nodes.append((np_, nR, qs[-1], i))
            g = try_goal(len(nodes) - 1)
            if g is not None:
                path, j = [g], len(nodes) - 1
                while j != -1:
                    path.append((nodes[j][0], nodes[j][1]))
                    j = nodes[j][3]
                return self._shortcut(path[::-1], q0, goal_ok)
        return None

    def _shortcut(self, path, q0, goal_ok, tries=40):
        """Drop waypoints while the whole path (re-tracked from the start) stays valid."""
        def ok(pth):
            qs = self.track_valid(q0, pth)
            return qs is not None and (goal_ok is None or goal_ok(qs[-1]))
        for _ in range(tries):
            if len(path) < 3:
                break
            i, j = sorted(self.rng.choice(len(path), 2, replace=False))
            if j - i < 2:
                continue
            cand = path[:i + 1] + path[j:]
            if ok(cand):
                path = cand
        return path
