"""ConstrainedCarry-v1: a Panda carries a grasped object from a start to a goal
region on a table under any subset of six simultaneous constraints.

Constraints (index: short name):
  0 O  keep-out pillar on the path (no contact)
  1 L  wide low barrier: lift over it (no contact)
  2 G  doorway: pass through a gap between two walls (no contact, below wall top)
  3 I  insertion: place into a tilted cup at the goal along its axis
  4 Y  yaw alignment: object yaw at placement matches a target (mod pi)
  5 S  surface contact: object stays on the table while carried

Inactive fixtures are parked far away. The constraint set is passed per reset
via options={"combo": "OG"} and is shared by all parallel envs of that reset.
"""
import math

import numpy as np
import sapien
import torch

from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.geometry.rotation_conversions import (
    axis_angle_to_matrix, matrix_to_quaternion, quaternion_to_matrix)

NAMES = ["obstacle", "lift", "gate", "insert", "yaw", "slide"]
SHORT = ["O", "L", "G", "I", "Y", "S"]
NC = len(NAMES)
PDIM = 4
INFEASIBLE = [{"S", "L"}, {"S", "I"}]

# 8 objects: (kind, half-sizes x, y, z) ; cylinders use (radius, radius, half-height)
OBJECTS = [
    ("box", 0.020, 0.020, 0.020),
    ("box", 0.015, 0.015, 0.015),
    ("box", 0.015, 0.0225, 0.030),
    ("box", 0.0175, 0.0175, 0.045),
    ("cyl", 0.020, 0.020, 0.030),
    ("cyl", 0.016, 0.016, 0.045),
    ("cyl", 0.022, 0.022, 0.020),
    ("box", 0.0125, 0.020, 0.025),
]
# held-out shapes for the fresh test set: sizes/aspect ratios outside the training set
# (longer box, thinner and wider cylinders, a tall square box). Never used for training.
NOVEL_OBJECTS = [
    ("box", 0.026, 0.012, 0.022),
    ("cyl", 0.012, 0.012, 0.040),
    ("box", 0.021, 0.021, 0.035),
    ("cyl", 0.024, 0.024, 0.026),
]
OBJECT_SETS = {"train": OBJECTS, "novel": NOVEL_OBJECTS}
OBJ_COLORS = [[0.85, 0.2, 0.2, 1], [0.9, 0.6, 0.1, 1], [0.2, 0.6, 0.85, 1], [0.6, 0.3, 0.8, 1],
              [0.2, 0.75, 0.35, 1], [0.95, 0.85, 0.2, 1], [0.4, 0.4, 0.45, 1], [0.9, 0.4, 0.6, 1]]

PILLAR_HALF = (0.03, 0.03, 0.07)
LOW_HALF = (0.22, 0.025, 0.04)
WALL_HALF = (0.15, 0.01, 0.06)
GAP = 0.13
CUP_IN = 0.03      # inner half width of cup
CUP_T = 0.005      # wall half thickness
CUP_DEPTH = 0.03   # wall height above the cup floor
SLOT_Y = (-0.09, 0.0, 0.09)
PARK = 3.0
GRIP_DEPTH = 0.012  # TCP sits this far below the object's top face
SLIDE_GRACE = 12   # steps allowed for the initial touch-down under the slide constraint


def combo_mask(combo, n, device):
    m = torch.zeros(n, NC, device=device)
    for ch in combo:
        m[:, SHORT.index(ch)] = 1.0
    return m


def tcp_rotation(yaw, tilt):
    """TCP orientation: tilt (horizontal rotation vector, (n,2)) applied after a
    top-down grasp with yaw. Returns (n,3,3)."""
    n = yaw.shape[0]
    c, s = torch.cos(yaw), torch.sin(yaw)
    Rz = torch.zeros(n, 3, 3, device=yaw.device)
    Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1
    Rx = torch.diag(torch.tensor([1.0, -1.0, -1.0], device=yaw.device)).expand(n, 3, 3)
    tv = torch.cat([tilt, torch.zeros(n, 1, device=yaw.device)], -1)
    return axis_angle_to_matrix(tv) @ Rz @ Rx


@register_env("ConstrainedCarry-v1", max_episode_steps=400)
class ConstrainedCarryEnv(BaseEnv):
    SUPPORTED_ROBOTS = ["panda"]
    agent: Panda

    def __init__(self, *args, robot_uids="panda", robot_init_qpos_noise=0.02, obj_set="train", **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.objects = OBJECT_SETS[obj_set]
        self.combo = ""
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        cams = []
        for name, eye in [("cam_left", [0.35, -0.55, 0.55]), ("cam_right", [0.35, 0.55, 0.55])]:
            cams.append(CameraConfig(name, sapien_utils.look_at(eye=eye, target=[0.0, 0.0, 0.05]),
                                     128, 128, np.pi / 2.5, 0.01, 10))
        return cams

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.6, -0.5, 0.6], target=[-0.05, 0.0, 0.05])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    # ------------------------------------------------------------------ scene
    def _box_actor(self, name, half, color, shapes=None):
        b = self.scene.create_actor_builder()
        mat = sapien.render.RenderMaterial(base_color=color)
        for pose, h in shapes or [(sapien.Pose(), half)]:
            b.add_box_collision(pose=pose, half_size=h)
            b.add_box_visual(pose=pose, half_size=h, material=mat)
        b.initial_pose = sapien.Pose(p=[PARK, 0, 0])
        return b.build_kinematic(name=name)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        objs, half = [], []
        phys = sapien.pysapien.physx.PhysxMaterial(static_friction=1.0, dynamic_friction=0.8, restitution=0)
        for i in range(self.num_envs):
            kind, hx, hy, hz = self.objects[i % len(self.objects)]
            b = self.scene.create_actor_builder()
            mat = sapien.render.RenderMaterial(base_color=OBJ_COLORS[i % len(OBJ_COLORS)])
            if kind == "box":
                b.add_box_collision(half_size=[hx, hy, hz], material=phys, density=600)
                b.add_box_visual(half_size=[hx, hy, hz], material=mat)
            else:  # sapien cylinders lie along x; rotate to z
                rot = sapien.Pose(q=[np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0])
                b.add_cylinder_collision(pose=rot, radius=hx, half_length=hz, material=phys, density=600)
                b.add_cylinder_visual(pose=rot, radius=hx, half_length=hz, material=mat)
            b.initial_pose = sapien.Pose(p=[0, 0, hz])
            b.set_scene_idxs([i])
            objs.append(b.build(name=f"obj-{i}"))
            self.remove_from_state_dict_registry(objs[-1])
            half.append([hx, hy, hz])
        self.obj = Actor.merge(objs, name="obj")
        self.add_to_state_dict_registry(self.obj)
        self.obj_half = torch.tensor(half, device=self.device)
        self.obj_is_cyl = torch.tensor([self.objects[i % len(self.objects)][0] == "cyl" for i in range(self.num_envs)],
                                       device=self.device)

        grey = [0.55, 0.55, 0.6, 1]
        self.pillar = self._box_actor("pillar", PILLAR_HALF, [0.3, 0.3, 0.35, 1])
        self.lowbar = self._box_actor("lowbar", LOW_HALF, [0.65, 0.45, 0.25, 1])
        off = GAP / 2 + WALL_HALF[0]
        self.door = self._box_actor("door", None, grey, shapes=[
            (sapien.Pose(p=[-off, 0, 0]), WALL_HALF), (sapien.Pose(p=[off, 0, 0]), WALL_HALF)])
        w = CUP_IN + CUP_T
        self.cup = self._box_actor("cup", None, [0.25, 0.55, 0.75, 1], shapes=[
            (sapien.Pose(p=[0, 0, -CUP_T]), (w + CUP_T, w + CUP_T, CUP_T)),
            (sapien.Pose(p=[w, 0, CUP_DEPTH / 2]), (CUP_T, w + CUP_T, CUP_DEPTH / 2)),
            (sapien.Pose(p=[-w, 0, CUP_DEPTH / 2]), (CUP_T, w + CUP_T, CUP_DEPTH / 2)),
            (sapien.Pose(p=[0, w, CUP_DEPTH / 2]), (w + CUP_T, CUP_T, CUP_DEPTH / 2)),
            (sapien.Pose(p=[0, -w, CUP_DEPTH / 2]), (w + CUP_T, CUP_T, CUP_DEPTH / 2))])
        b = self.scene.create_actor_builder()
        b.add_cylinder_visual(pose=sapien.Pose(q=[np.cos(np.pi / 4), 0, np.sin(np.pi / 4), 0]), radius=0.025,
                              half_length=0.001, material=sapien.render.RenderMaterial(base_color=[0, 1, 0, 0.6]))
        b.add_box_visual(pose=sapien.Pose(p=[0.025, 0, 0]), half_size=[0.025, 0.003, 0.0015],
                         material=sapien.render.RenderMaterial(base_color=[0, 0.6, 0, 1]))
        b.initial_pose = sapien.Pose()
        self.goal_site = b.build_kinematic(name="goal_site")
        self.fixtures = {"O": self.pillar, "L": self.lowbar, "G": self.door, "I": self.cup}

    # ------------------------------------------------------------- episodes
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.combo = options.get("combo", self.combo)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            # all randomness is drawn regardless of combo -> identical layouts per seed
            start = torch.stack([torch.rand(b) * 0.2 - 0.12, -0.30 + torch.rand(b) * 0.03], -1)
            goal = torch.stack([torch.rand(b) * 0.2 - 0.12, 0.27 + torch.rand(b) * 0.03], -1)
            yaw0 = (torch.rand(b) - 0.5) * math.pi
            slots = torch.argsort(torch.rand(b, 3), -1)          # slot index for O, L, G
            slot_y = torch.tensor(SLOT_Y)[slots]
            frac = (slot_y - start[:, 1:2]) / (goal[:, 1:2] - start[:, 1:2])
            path_x = start[:, :1] + frac * (goal[:, :1] - start[:, :1])
            sgn = torch.where(torch.rand(b, 3) < 0.5, -1.0, 1.0)
            pillar_xy = torch.stack([path_x[:, 0] + (torch.rand(b) - 0.5) * 0.04, slot_y[:, 0]], -1)
            low_xy = torch.stack([path_x[:, 1], slot_y[:, 1]], -1)
            gate_xy = torch.stack([path_x[:, 2] + sgn[:, 2] * (0.04 + torch.rand(b) * 0.06), slot_y[:, 2]], -1)
            tilt_ang = math.radians(20) + torch.rand(b) * math.radians(15)
            tilt_az = torch.rand(b) * 2 * math.pi
            yaw_t = (torch.rand(b) - 0.5) * math.pi
            yaw_t = torch.where((yaw_t - yaw0).abs() < 0.5, yaw_t + 0.8 * torch.sign(yaw_t - yaw0 + 1e-6), yaw_t)
            yaw_t = (yaw_t + math.pi / 2) % math.pi - math.pi / 2

            hz = self.obj_half[env_idx, 2]
            qz = torch.stack([torch.cos(yaw0 / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw0 / 2)], -1)
            self.obj.set_pose(Pose.create_from_pq(torch.cat([start, hz[:, None]], -1), qz))

            # cup axis: tilt about horizontal axis perpendicular to azimuth
            tv = torch.stack([-torch.sin(tilt_az), torch.cos(tilt_az), torch.zeros(b)], -1) * tilt_ang[:, None]
            Rc = axis_angle_to_matrix(tv)
            axis = Rc[:, :, 2]
            floor_z = 0.025
            cup_p = torch.cat([goal, torch.full((b, 1), floor_z)], -1)
            q_cup = matrix_to_quaternion(Rc)

            m = combo_mask(self.combo, b, self.device)
            ident = torch.tensor([1.0, 0, 0, 0]).expand(b, 4)
            z = lambda h: torch.full((b, 1), h)
            act = lambda i: m[:, i:i + 1] > 0
            park = lambda xy: torch.cat([xy + torch.tensor([PARK, 0.0]), torch.zeros(b, 1)], -1)
            # fixtures stay parked until activate_fixtures() is called after the scripted grasp
            if not hasattr(self, "fix_pose"):
                self.fix_pose = {k: torch.zeros(self.num_envs, 7) for k in self.fixtures}
            for k, p, q in [("O", torch.cat([pillar_xy, z(PILLAR_HALF[2])], -1), ident),
                            ("L", torch.cat([low_xy, z(LOW_HALF[2])], -1), ident),
                            ("G", torch.cat([gate_xy, z(WALL_HALF[2])], -1), ident),
                            ("I", cup_p, q_cup)]:
                i = SHORT.index(k)
                self.fix_pose[k][env_idx] = torch.cat([torch.where(act(i), p, park(p[:, :2])), q], -1)
                self.fixtures[k].set_pose(Pose.create_from_pq(park(p[:, :2]), q))
            gq = torch.stack([torch.cos(yaw_t / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw_t / 2)], -1)
            gq = torch.where(act(4), gq, ident)
            self.goal_site.set_pose(Pose.create_from_pq(torch.cat([goal, z(0.001)], -1), gq))

            prm = torch.zeros(b, NC, PDIM)
            prm[:, 0, :2] = pillar_xy
            prm[:, 1, :2] = low_xy
            prm[:, 2, :2] = gate_xy
            prm[:, 3, :3] = axis
            prm[:, 4, 0], prm[:, 4, 1] = torch.cos(2 * yaw_t), torch.sin(2 * yaw_t)
            if not hasattr(self, "cparams"):
                self.cparams = torch.zeros(self.num_envs, NC, PDIM)
                self.cmask = torch.zeros(self.num_envs, NC)
                self.goal_xy = torch.zeros(self.num_envs, 2)
                self.yaw_target = torch.zeros(self.num_envs)
                self.cup_floor = torch.zeros(self.num_envs, 3)
                self.viol = {k: torch.zeros(self.num_envs) for k in ["contact", "contact_obj", "slide", "gate_over"]}
            self.cparams[env_idx] = prm
            self.cmask[env_idx] = m
            self.goal_xy[env_idx] = goal
            self.yaw_target[env_idx] = yaw_t
            self.cup_floor[env_idx] = cup_p
            for v in self.viol.values():
                v[env_idx] = 0.0
            self.armed = torch.zeros(self.num_envs, dtype=torch.bool)
            self.armed_steps = torch.zeros(self.num_envs, dtype=torch.long)

    def activate_fixtures(self):
        """Move active fixtures into place and start tracking violations."""
        for k, actor in self.fixtures.items():
            actor.set_pose(Pose.create_from_pq(self.fix_pose[k][:, :3], self.fix_pose[k][:, 3:]))
        if self.gpu_sim_enabled:
            # pose writes outside reset are only pushed to PhysX by an explicit apply/fetch
            self.scene._gpu_apply_all()
            self.scene.px.gpu_update_articulation_kinematics()
            self.scene._gpu_fetch_all()
        for v in self.viol.values():
            v.zero_()
        self.armed[:] = True
        self.armed_steps.zero_()

    # ------------------------------------------------------------ geometry
    def obj_corners(self):
        """(n, 8, 3) world coordinates of the object's bounding-box corners."""
        s = torch.tensor([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], device=self.device).float()
        local = s[None] * self.obj_half[:, None]
        R = quaternion_to_matrix(self.obj.pose.q)
        return local @ R.transpose(1, 2) + self.obj.pose.p[:, None]

    def obj_yaw(self):
        R = quaternion_to_matrix(self.obj.pose.q)
        return torch.atan2(R[:, 1, 0], R[:, 0, 0])

    # ----------------------------------------------------------- evaluation
    def _contact(self, a, b):
        return torch.linalg.norm(self.scene.get_pairwise_contact_forces(a, b), dim=-1)

    def evaluate(self):
        robot_links = [self.agent.robot.links_map[n] for n in
                       ("panda_hand", "panda_leftfinger", "panda_rightfinger", "panda_link7", "panda_link6")]
        f_obj = torch.zeros(self.num_envs, device=self.device)
        f_rob = torch.zeros(self.num_envs, device=self.device)
        for f in (self.pillar, self.lowbar, self.door):
            f_obj = torch.maximum(f_obj, self._contact(self.obj, f))
            for l in robot_links:
                f_rob = torch.maximum(f_rob, self._contact(l, f))
        for l in robot_links:
            f_rob = torch.maximum(f_rob, self._contact(l, self.cup))
        force = torch.maximum(f_obj, f_rob)
        corners = self.obj_corners()
        bottom = corners[..., 2].min(-1).values
        grasped = self.agent.is_grasping(self.obj)
        if hasattr(self, "armed"):
            zero = torch.zeros_like(bottom)
            self.viol["contact"] = torch.maximum(self.viol["contact"], torch.where(self.armed, force, zero))
            self.viol["contact_obj"] = torch.maximum(self.viol["contact_obj"], torch.where(self.armed, f_obj, zero))
            self.viol["slide"] = torch.maximum(self.viol["slide"], torch.where(self.armed & grasped & (self.armed_steps > SLIDE_GRACE), bottom, zero))
            near_gate = self.armed & ((self.obj.pose.p[:, 1] - self.cparams[:, 2, 1]).abs() < 0.03)
            self.viol["gate_over"] = torch.maximum(self.viol["gate_over"], torch.where(near_gate, bottom, zero))

        p = self.obj.pose.p
        on_goal = torch.linalg.norm(p[:, :2] - self.goal_xy, dim=-1) <= 0.03
        resting = bottom <= 0.006
        # insertion: object center inside the cup volume
        rel = p - self.cup_floor
        axis = self.cparams[:, 3, :3]
        along = (rel * axis).sum(-1)
        lateral = torch.linalg.norm(rel - along[:, None] * axis, dim=-1)
        in_cup = (along > 0) & (along < CUP_DEPTH + 0.03) & (lateral < CUP_IN)
        d = (self.obj_yaw() - self.yaw_target) % math.pi
        yaw_err = torch.minimum(d, math.pi - d)
        m = self.cmask.bool()
        placed = torch.where(m[:, 3], in_cup, on_goal & resting) & ~grasped
        ok = {
            "goal": placed,
            "obstacle": self.viol["contact"] <= 1.0,
            "lift": self.viol["contact"] <= 1.0,
            "gate": (self.viol["contact"] <= 1.0) & (self.viol["gate_over"] < WALL_HALF[2] * 2 - 0.01),
            "insert": in_cup,
            "yaw": yaw_err <= math.radians(12),
            "slide": self.viol["slide"] <= 0.008,
        }
        success = ok["goal"].clone()
        for i, n in enumerate(NAMES):
            success &= ok[n] | ~m[:, i]
        out = {"success": success, "yaw_err": yaw_err, "contact_force": self.viol["contact"],
               "contact_obj": self.viol["contact_obj"], "gate_over": self.viol["gate_over"],
               "slide_height": self.viol["slide"], "is_grasped": grasped}
        out.update({"pass_" + k: v for k, v in ok.items()})
        return out

    def _after_control_step(self):
        # counted here (once per control step), not in evaluate(), which get_obs() also calls
        if hasattr(self, "armed"):
            self.armed_steps += self.armed.long()

    def _get_obs_extra(self, info: dict):
        return dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
            obj_pose=self.obj.pose.raw_pose,
            obj_half=self.obj_half,
            goal_xy=self.goal_xy,
            cparams=self.cparams.flatten(1),
            cmask=self.cmask,
        )

    def compute_dense_reward(self, obs, action, info):
        return info["success"].float()

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info)
