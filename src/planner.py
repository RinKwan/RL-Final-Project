"""MPPI / Predictive Sampling planner on top of mujoco.rollout."""
import os

import mujoco
import numpy as np
from mujoco import rollout

from .cost import CostParams, Reference, total_cost
from .geometry import yaw_about_z
from .mppi_core import KnotSchedule, SamplingOptimizer


class SamplingPlanner:
    """mode='mppi' (weighted average), 'ps' (Predictive Sampling, best sample only) or 'cem'."""

    def __init__(self, env, mppi_cfg, cost_cfg, mode="mppi", seed=0, omega_des=None):
        self.env = env
        m = env.model
        self.model = m
        self.dt = m.opt.timestep
        c = dict(cost_cfg)
        if omega_des is not None:
            c["omega_des"] = omega_des
        c.setdefault("radius", env.info.contact_radius)
        c.setdefault("half_height", env.cfg["cylinder"]["half_height"])
        c.setdefault("tip_radius", env.info.tip_radius)
        c["dt"] = self.dt
        c.setdefault("drop_height", env.cfg["task"]["drop_height"])
        c.setdefault("drop_tilt_deg", env.cfg["task"]["drop_tilt_deg"])
        self.params = CostParams.from_dict(c)
        self.ref = Reference(p0=env.p0, u_home=env.u_home, hinge=(env.kind == "hinge"))
        self.n_tips = env.info.n_tips

        sched = KnotSchedule(mppi_cfg["horizon"], mppi_cfg["knots"], self.dt)
        groups = None
        if mppi_cfg.get("noise_mode", "all") == "finger":
            groups = [np.where(env.info.act_finger == k)[0] for k in range(len(env.info.fingers))]
        self.opt = SamplingOptimizer(
            sched, env.u_home, env.info.ctrl_lo, env.info.ctrl_hi,
            n_samples=mppi_cfg["samples"], sigma=mppi_cfg["sigma"], lam=mppi_cfg["lambda"],
            mode=mode, normalize_cost=mppi_cfg.get("normalize_cost", True), seed=seed,
            groups=groups, sigma_other=mppi_cfg.get("sigma_other", 0.0),
            elite_frac=mppi_cfg.get("elite_frac", 0.1), std_min_frac=mppi_cfg.get("std_min_frac", 0.2))
        self.n_exec = max(1, int(round(mppi_cfg["replan_interval"] / self.dt)))
        self.iterations = int(mppi_cfg.get("iterations", 1))

        nthread = int(mppi_cfg.get("nthread", 0)) or (os.cpu_count() or 1)
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self._multithread = nthread > 1
        self.history = []
        self.psi = None       # unwrapped yaw of the cylinder (rad)
        self.psi_ref = None   # moving target angle for rot_mode="angle"

    def _rollout(self, x0, ctrl):
        M = ctrl.shape[0]
        init = np.ascontiguousarray(np.tile(x0, (M, 1)))
        ctrl = np.ascontiguousarray(ctrl, dtype=np.float64)
        if self._multithread:  # MuJoCo >= 3.3 accepts one MjData per thread
            try:
                _, sens = rollout.rollout(self.model, self.datas, init, ctrl)
                return sens
            except Exception:
                self._multithread = False
        _, sens = rollout.rollout(self.model, self.datas[0], init, ctrl)
        return sens

    def _update_reference(self):
        """Advance psi_ref by omega_des * replan interval; return the clipped lag psi - psi_ref."""
        yaw = float(yaw_about_z(self.env.cyl_quat()))
        if self.psi is None:
            self.psi = self.psi_ref = yaw
            return 0.0
        self.psi += (yaw - self.psi + np.pi) % (2 * np.pi) - np.pi  # unwrap
        self.psi_ref += self.params.omega_des * self.n_exec * self.dt
        lag = self.psi - self.psi_ref
        L = self.params.lag_max
        if abs(lag) > L:  # do not let the reference run away while the cylinder is stuck
            lag = float(np.clip(lag, -L, L))
            self.psi_ref = self.psi - lag
        return lag

    def plan(self, data):
        """Run MPPI iteration(s) from the current state; return the next n_exec controls."""
        x0 = self.env.state()
        u_prev = data.ctrl.copy()
        lag = self._update_reference()
        for _ in range(self.iterations):
            self.opt.iterate(
                lambda ctrl: self._rollout(x0, ctrl),
                lambda sens, ctrl: total_cost(sens, ctrl, u_prev, self.ref, self.params, self.n_tips, lag))
        self.history.append(dict(self.opt.last, t=data.time, lag=lag))
        u = self.opt.controls(self.n_exec)
        self.opt.shift(self.n_exec * self.dt)
        return u
