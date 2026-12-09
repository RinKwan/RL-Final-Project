"""Environment: load a scene, reset to the grasp, and read out task quantities."""
import json
import os

import mujoco
import numpy as np

from .geometry import quat_axis_z, quat_about_z, quat_mul
from .scene import build_model


def load_grasp(cfg):
    path = cfg.get("grasp_file", "results/grasp.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        g = json.load(f)
    return {k: np.asarray(v) if isinstance(v, list) else v for k, v in g.items()}


class Env:
    def __init__(self, cfg, kind="free", grasp=None, require_grasp=True):
        self.cfg = cfg
        self.kind = kind
        self.grasp = grasp if grasp is not None else load_grasp(cfg)
        if self.grasp is None and require_grasp:
            raise FileNotFoundError("No grasp file. Run: python scripts/find_grasp.py")
        center = None if self.grasp is None else self.grasp["center"]
        self.model, self.info = build_model(cfg, kind, center)
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep
        self.cyl = self.info.cyl_body
        jid = self.model.body_jntadr[self.cyl]
        self.cyl_qadr = self.model.jnt_qposadr[jid]
        self.yaw_qadr = self.model.jnt_qposadr[self.model.joint("cyl_hinge").id] if kind != "free" else None
        self.cyl_vadr = self.model.jnt_dofadr[jid]
        t = cfg["task"]
        self.drop_height = t["drop_height"]
        self.drop_tilt = np.deg2rad(t["drop_tilt_deg"])
        if self.grasp is not None:
            self.u_home = np.asarray(self.grasp["ctrl"], float)
            self.p0 = np.asarray(self.grasp["center"], float)
        else:
            self.u_home = self.info.pose(0.05, 0.05, 0.5)
            self.p0 = np.asarray(center if center is not None else [0.05, 0, 0.32], float)

    # ------------------------------------------------------------ reset
    def reset(self, seed=None):
        m, d = self.model, self.data
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(m, d)
        if self.grasp is not None:
            d.qpos[self.info.act_qadr] = self.grasp["hand_qpos"]
            if self.kind == "free":
                q = np.asarray(self.grasp["obj_qpos"], float).copy()
                if seed is not None:  # small random perturbation for repeated trials
                    q[:2] += rng.uniform(-0.001, 0.001, 2)
                    q[3:7] = quat_mul(quat_about_z(rng.uniform(-np.pi, np.pi)), q[3:7])
                d.qpos[self.cyl_qadr:self.cyl_qadr + 7] = q
            elif seed is not None:
                d.qpos[self.yaw_qadr] = rng.uniform(-np.pi, np.pi)
            if seed is not None:
                d.qpos[self.info.act_qadr] += rng.uniform(-0.01, 0.01, self.model.nu)
        d.ctrl[:] = self.u_home
        mujoco.mj_forward(m, d)
        return d

    # ------------------------------------------------------------ readouts
    def cyl_pos(self):
        return self.data.xpos[self.cyl].copy()

    def cyl_quat(self):
        return self.data.xquat[self.cyl].copy()

    def omega(self):
        """Angular velocity of the cylinder in the world frame."""
        res = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.cyl, res, 0)
        return res[:3]

    def omega_z(self):
        """Clockwise seen from above is negative (world z points up)."""
        return float(self.omega()[2])

    def tilt(self):
        return float(np.arccos(np.clip(quat_axis_z(self.cyl_quat())[2], -1, 1)))

    def is_dropped(self):
        if self.kind == "hinge":
            return False
        return bool(self.cyl_pos()[2] < self.p0[2] - self.drop_height or self.tilt() > self.drop_tilt)

    def finger_contacts(self):
        """Set of finger indices touching the cylinder."""
        d, obj = self.data, self.info.obj_geoms
        fingers = set()
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = (c.geom[0], c.geom[1]) if hasattr(c, "geom") else (c.geom1, c.geom2)
            other = g2 if g1 in obj else (g1 if g2 in obj else None)
            if other is not None:
                k = self.info.finger_of_geom(other)
                if k >= 0:
                    fingers.add(k)
        return fingers

    def state(self):
        spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        x = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, x, spec)
        return x
