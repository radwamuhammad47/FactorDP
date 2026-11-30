"""WorkcellAssembly: a Panda picks a square nut and seats it on a peg in a
workcell, under any subset of six simultaneous constraints. Every element of
the cell is part of the scene from the first step (the scene is rebuilt per
episode), and the robot does the whole task, grasp included.

Constraints (index: short name: real-world counterpart):
  0 O  obstacle   a tall fixture post on the path; no contact
  1 L  duct       a low cable duct across the cell; lift over it, no contact
  2 G  gap        two tall racks with a narrow gap; pass between, no contact
  3 I  tilted     the peg is tilted 15-25 deg; seat the nut along its axis
  4 Y  keyed      the nut handle must rest in the key cradle at the peg base
  5 F  force      fragile part: nut contact force (peg, table) stays below F_MAX

The nut starts on the +y side of the cell and the peg is on the -y side; the
path fixtures occupy distinct slots in between. An overhead camera gantry caps
the tool height at Z_CEIL above the table, so the post and the racks cannot be
cleared from above, while the duct can.

  env = WorkcellAssembly(); env.set_task("OI", seed=3); env.reset()
"""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import SquareNutObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import array_to_string, new_body, new_geom, new_site

from .rules import NAMES, NC, SHORT, combo_mask  # noqa: F401  (re-exported)

TABLE_Z = 0.82
PEG_HALF = 0.021            # nut hole half-width is 0.02275: 1.75 mm clearance, ~5 deg yaw tolerance
PEG_H = 0.10
NUT_HANDLE = 0.054          # handle centre from the nut centre (nut frame +x)
POST_R, POST_H = 0.03, 0.21
DUCT_HALF_X, DUCT_HALF_Y = 0.30, 0.025
RACK_HALF = (0.12, 0.03)    # x, y half sizes of each rack
KEY_R, KEY_T = 0.066, 0.03  # cradle post radius from the peg axis, tangential offset
F_MAX = 15.0                # N, nut-peg contact force limit when F is active
SLOTS = (0.10, 0.0, -0.10)  # y positions available to path fixtures
Z_CEIL = 0.20               # max tool (grip site) height above the table
HOME_YAW = 0.4              # joint-0 offset: the arm starts above the parts area
CONTACT_EPS = 0.5           # N; any larger contact with a fixture is a violation

GREY = "0.55 0.57 0.6 1"
YELLOW = "0.85 0.7 0.15 1"
STEEL = "0.35 0.37 0.4 1"


class WorkcellAssembly(ManipulationEnv):
    def __init__(self, robots="Panda", controller_configs=None, has_offscreen_renderer=True, control_freq=20,
                 horizon=300, camera_names=("agentview", "robot0_eye_in_hand"), seed=None, **kw):
        self.table_full_size = (0.8, 0.8, 0.05)
        self.table_offset = (0, 0, TABLE_Z)
        self.combo, self.p = "", None
        self.set_task("", 0)
        super().__init__(robots=robots, controller_configs=controller_configs, use_camera_obs=False,
                         has_renderer=False, has_offscreen_renderer=has_offscreen_renderer, control_freq=control_freq,
                         horizon=horizon, ignore_done=True, hard_reset=True, camera_names=list(camera_names),
                         seed=seed, **kw)

    # ------------------------------------------------------------ task sampling
    def set_task(self, combo, seed):
        """Sample the cell layout for constraint set `combo` (e.g. "OGY"); applied at the next reset()."""
        rng = np.random.default_rng(seed)
        self.combo = "".join(c for c in SHORT if c in combo)
        p = {}
        p["nut_xy"] = np.array([rng.uniform(-0.08, 0.02), rng.uniform(0.27, 0.30)])
        p["nut_yaw"] = rng.uniform(-np.pi, np.pi)
        p["peg_xy"] = np.array([rng.uniform(-0.06, 0.04), rng.uniform(-0.28, -0.25)])
        p["peg_yaw"] = rng.uniform(0, np.pi / 2)
        if "I" in self.combo:
            th, ph = np.deg2rad(rng.uniform(15, 25)), rng.uniform(np.deg2rad(30), np.deg2rad(150))
            p["peg_axis"] = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        else:
            p["peg_axis"] = np.array([0.0, 0.0, 1.0])
        p["key_yaw"] = p["peg_yaw"] + (np.pi / 2) * rng.integers(4)   # handle direction in the peg's frame
        path = [c for c in "OLG" if c in self.combo]
        # the post may not take the slot next to the peg: there it blocks the forearm during insertion
        while True:
            slots = rng.permutation(len(SLOTS))[:len(path)]
            if "O" not in path or slots[path.index("O")] != len(SLOTS) - 1:
                break
        line = lambda y: p["nut_xy"][0] + (p["peg_xy"][0] - p["nut_xy"][0]) * (p["nut_xy"][1] - y) / (
            p["nut_xy"][1] - p["peg_xy"][1])
        # with both a post and a gap, the gap is offset to one side so that a route around the post exists
        side = rng.choice([-1, 1])
        gap_off = side * rng.uniform(0.08, 0.11) if "O" in path and "G" in path else rng.uniform(-0.02, 0.02)
        for c, s in zip(path, slots):
            y = SLOTS[s] + rng.uniform(-0.01, 0.01)
            if c == "O":
                p["post_xy"] = np.array([line(y) + rng.uniform(-0.015, 0.015), y])
            elif c == "L":
                p["duct_y"], p["duct_h"] = y, rng.uniform(0.10, 0.14)
            else:
                p["gap_xy"], p["gap_w"] = np.array([line(y) + gap_off, y]), rng.uniform(0.20, 0.22)
                p["rack_h"] = rng.uniform(0.20, 0.22)
        self.p = p

    def peg_rotation(self):
        """Peg frame: z along the peg axis, x along the peg's square face at peg_yaw."""
        z = self.p["peg_axis"]
        Rz = Rotation.from_rotvec([0, 0, self.p["peg_yaw"]])
        tilt = Rotation.align_vectors([z], [[0, 0, 1]])[0]
        return tilt * Rz

    # ------------------------------------------------------------ model
    def _fixture(self, name, geoms, pos, quat=(1, 0, 0, 0)):
        """Static body with collision + visual box/cylinder geoms: geoms = [(type, size, pos, rgba)]."""
        b = new_body(name=name, pos=array_to_string(pos), quat=array_to_string(quat))
        for i, (typ, size, gpos, rgba) in enumerate(geoms):
            b.append(new_geom(name=f"{name}_g{i}", type=typ, size=size, pos=gpos, group=0, rgba=rgba,
                              friction=(1, 0.005, 0.0001), solimp=(0.998, 0.998, 0.001), solref=(0.02, 1)))
            b.append(new_geom(name=f"{name}_v{i}", type=typ, size=size, pos=gpos, group=1, rgba=rgba,
                              conaffinity=0, contype=0))
        return b

    def _load_model(self):
        super()._load_model()
        self.robots[0].robot_model.set_base_xpos(self.robots[0].robot_model.base_xpos_offset["table"](
            self.table_full_size[0]))
        arena = TableArena(table_full_size=self.table_full_size, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])
        p, wb = self.p, arena.worldbody
        q = self.peg_rotation().as_quat(scalar_first=True)
        base = np.array([*p["peg_xy"], TABLE_Z])
        peg = self._fixture("peg", [("box", (PEG_HALF, PEG_HALF, PEG_H / 2 + 0.01), (0, 0, PEG_H / 2 - 0.01), STEEL)],
                            base, q)
        peg.append(new_site(name="peg_top", pos=(0, 0, PEG_H), size=(0.003,), rgba=(0, 0, 0, 0)))
        wb.append(peg)
        self.fixture_names = ["peg"]
        if "Y" in self.combo:
            k = p["key_yaw"]
            u, v = np.array([np.cos(k), np.sin(k), 0]), np.array([-np.sin(k), np.cos(k), 0])
            geoms = [("box", (0.006, 0.006, 0.008), KEY_R * u + s * KEY_T * v + [0, 0, 0.008], YELLOW) for s in (1, -1)]
            wb.append(self._fixture("key", geoms, base))
        if "O" in self.combo:
            wb.append(self._fixture("post", [("cylinder", (POST_R, POST_H / 2), (0, 0, POST_H / 2), GREY)],
                                    [*p["post_xy"], TABLE_Z]))
            self.fixture_names.append("post")
        if "L" in self.combo:
            h = p["duct_h"]
            wb.append(self._fixture("duct", [("box", (DUCT_HALF_X, DUCT_HALF_Y, h / 2), (0, 0, h / 2), YELLOW)],
                                    [0.0, p["duct_y"], TABLE_Z]))
            self.fixture_names.append("duct")
        if "G" in self.combo:
            off, h = p["gap_w"] / 2 + RACK_HALF[0], p["rack_h"]
            geoms = [("box", (RACK_HALF[0], RACK_HALF[1], h / 2), (s * off, 0, h / 2), GREY) for s in (1, -1)]
            wb.append(self._fixture("racks", geoms, [*p["gap_xy"], TABLE_Z]))
            self.fixture_names.append("racks")
        self.nut = SquareNutObject(name="nut")
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots],
                                      mujoco_objects=[self.nut])

    def _setup_references(self):
        super()._setup_references()
        m = self.sim.model
        self.nut_body = m.body_name2id(self.nut.root_body)
        self.nut_geoms = {m.geom_name2id(g) for g in self.nut.contact_geoms}
        self.handle_site = m.site_name2id(self.nut.important_sites["handle"])
        self.peg_geoms = {m.geom_name2id("peg_g0")}
        self.seat_geoms = self.peg_geoms | {m.geom_name2id("table_collision")}
        self.path_geoms = {m.geom_name2id(f"{n}_g{i}") for n in self.fixture_names[1:]
                           for i in range(2) if f"{n}_g{i}" in m._geom_name2id}
        robot = self.robots[0]
        self.robot_geoms = {m.geom_name2id(g) for g in robot.robot_model.contact_geoms + robot.gripper["right"].contact_geoms
                            if g in m._geom_name2id}
        self.finger_geoms = {m.geom_name2id(g) for g in robot.gripper["right"].contact_geoms if g in m._geom_name2id}

    def _reset_internal(self):
        super()._reset_internal()
        r = self.robots[0]
        self.sim.data.qpos[r._ref_joint_pos_indexes[0]] += HOME_YAW
        r.part_controllers["right"].update_initial_joints(self.sim.data.qpos[r._ref_joint_pos_indexes])
        x, y = self.p["nut_xy"]
        q = Rotation.from_rotvec([0, 0, self.p["nut_yaw"]]).as_quat(scalar_first=True)
        self.sim.data.set_joint_qpos(self.nut.joints[0], np.array([x, y, TABLE_Z + 0.011, *q]))
        self.sim.forward()
        self.viol = {"contact": 0.0, "force": 0.0}
        self.worst_pair = None

    # ------------------------------------------------------------ monitoring
    def _post_action(self, action):
        reward, done, info = super()._post_action(action)
        f_path, f_peg = self._contact_forces()
        self.viol["contact"] = max(self.viol["contact"], f_path)
        self.viol["force"] = max(self.viol["force"], f_peg)
        return reward, done, info

    def _contact_forces(self):
        """Max normal force of (robot or nut) vs path fixtures, and of nut vs peg or table."""
        d, f6 = self.sim.data, np.zeros(6)
        f_path = f_peg = 0.0
        movers = self.robot_geoms | self.nut_geoms
        for i in range(d.ncon):
            c = d.contact[i]
            g = {c.geom1, c.geom2}
            hit_path = bool(g & self.path_geoms) and bool(g & movers)
            hit_peg = bool(g & self.seat_geoms) and bool(g & self.nut_geoms)
            if hit_path or hit_peg:
                mujoco.mj_contactForce(self.sim.model._model, d._data, i, f6)
                if hit_path and abs(f6[0]) > f_path:
                    f_path = abs(f6[0])
                    m = self.sim.model
                    self.worst_pair = (m.geom_id2name(c.geom1), m.geom_id2name(c.geom2))
                if hit_peg:
                    f_peg = max(f_peg, abs(f6[0]))
        return f_path, f_peg

    def nut_pose(self):
        d = self.sim.data
        return d.body_xpos[self.nut_body].copy(), d.body_xmat[self.nut_body].reshape(3, 3).copy()

    def handle_pos(self):
        return self.sim.data.site_xpos[self.handle_site].copy()

    def seated(self):
        """Nut around the peg near its base, measured in the peg frame."""
        pos, R = self.nut_pose()
        base = np.array([*self.p["peg_xy"], TABLE_Z])
        Rp = self.peg_rotation().as_matrix()
        rel = Rp.T @ (pos - base)
        return bool(np.linalg.norm(rel[:2]) < 0.012 and rel[2] < 0.035)

    def handle_ok(self):
        """Handle direction (nut +x, projected perpendicular to the peg axis) within 20 deg of the key."""
        _, R = self.nut_pose()
        Rp = self.peg_rotation().as_matrix()
        hx = Rp.T @ R[:, 0]
        k = self.p["key_yaw"] - self.p["peg_yaw"]
        ang = np.arctan2(hx[1], hx[0]) - k
        return bool(abs((ang + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(20))

    def released(self):
        d = self.sim.data
        for i in range(d.ncon):
            g = {d.contact[i].geom1, d.contact[i].geom2}
            if g & self.finger_geoms and g & self.nut_geoms:
                return False
        return True

    def evaluate(self):
        """Per-rule pass flags and overall success (call at the end of an episode)."""
        seated, rel = self.seated(), self.released()
        out = {"seated": seated, "released": rel,
               "pass_contact": self.viol["contact"] < CONTACT_EPS,
               "pass_Y": "Y" not in self.combo or self.handle_ok(),
               "pass_F": "F" not in self.combo or self.viol["force"] < F_MAX,
               "max_peg_force": self.viol["force"], "max_path_force": self.viol["contact"]}
        out["worst_pair"] = self.worst_pair
        out["success"] = bool(seated and rel and out["pass_contact"] and out["pass_Y"] and out["pass_F"])
        return out

    def reward(self, action=None):
        return float(self.seated())

    def _check_success(self):
        return self.evaluate()["success"]
