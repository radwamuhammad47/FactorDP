"""Batched damped-least-squares IK for the Panda TCP, used by the expert and by
every policy (policies output TCP pose targets; this shared layer turns them into
pd_joint_pos targets)."""
import torch

from mani_skill.agents.controllers.utils.kinematics import Kinematics
from mani_skill.utils.geometry.rotation_conversions import matrix_to_axis_angle


class BatchIK:
    def __init__(self, u, iters=3, damping=0.03, rot_weight=0.5):
        arm = u.agent.controller.controllers["arm"]
        self.kin = Kinematics(u.agent.urdf_path, u.agent.ee_link_name, u.agent.robot, arm.active_joint_indices)
        self.idx = arm.active_joint_indices
        lim = u.agent.robot.get_qlimits()[0, self.idx]
        self.lo, self.hi = lim[:, 0] + 0.02, lim[:, 1] - 0.02
        self.base = u.agent.robot.pose
        self.iters, self.lam, self.wr = iters, damping, rot_weight
        self.q = None

    def reset(self, u):
        self.q = u.agent.robot.get_qpos()[:, self.idx].clone()

    def fk(self, q):
        return self.kin.pk_chain.forward_kinematics(q).get_matrix()

    @torch.no_grad()
    def solve(self, pos_world, R_target):
        """Warm-started from the previous solution, so successive targets stay on
        one IK branch."""
        p_t = pos_world - self.base.p
        q = self.q.clone()
        eye = torch.eye(6, device=q.device)
        for _ in range(self.iters):
            T = self.fk(q)
            e_p = p_t - T[:, :3, 3]
            e_r = matrix_to_axis_angle(R_target @ T[:, :3, :3].transpose(1, 2))
            e = torch.cat([e_p, self.wr * e_r], -1)
            J = self.kin.pk_chain.jacobian(q)
            J = torch.cat([J[:, :3], self.wr * J[:, 3:]], 1)
            JJt = J @ J.transpose(1, 2) + self.lam ** 2 * eye
            dq = (J.transpose(1, 2) @ torch.linalg.solve(JJt, e[..., None]))[..., 0]
            q = torch.minimum(torch.maximum(q + dq.clamp(-0.2, 0.2), self.lo), self.hi)
        self.q = q
        return q
