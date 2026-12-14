"""MPPI / Predictive Sampling / CEM planner on top of mujoco.rollout.

Speed options (config keys under `mppi`):
  samples          number of rollouts M per replan (the main cost driver)
  plan_timestep    timestep of the planning model; None = same as the plant (0.005 s).
                   0.01 halves the number of rollout steps for the same horizon.
  persistent_pool  keep one MuJoCo rollout thread pool alive for the whole episode
                   instead of creating threads on every replan (MuJoCo >= 3.3).
  nthread          rollout threads, 0 = all CPU cores
"""
import copy
import os
import time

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
        self.plant_dt = m.opt.timestep
        plan_dt = mppi_cfg.get("plan_timestep") or self.plant_dt
        if abs(plan_dt - self.plant_dt) > 1e-12:
            self.pmodel = copy.deepcopy(m)   # planning model: same physics, coarser step
            self.pmodel.opt.timestep = plan_dt
        else:
            self.pmodel = m
        self.dt = plan_dt  # step of the rollouts (and of the cost sums)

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
        # number of PLANT steps between replans
        self.n_exec = max(1, int(round(mppi_cfg["replan_interval"] / self.plant_dt)))
        self.iterations = int(mppi_cfg.get("iterations", 1))

        nthread = int(mppi_cfg.get("nthread", 0)) or (os.cpu_count() or 1)
        self.datas = [mujoco.MjData(self.pmodel) for _ in range(nthread)]
        self._multithread = nthread > 1
        self._pool = None
        if self._multithread and mppi_cfg.get("persistent_pool", True) and hasattr(rollout, "Rollout"):
            try:
                self._pool = rollout.Rollout(nthread=nthread)
            except Exception:
                self._pool = None
        self.history = []
        self.psi = None       # unwrapped yaw of the cylinder (rad)
        self.psi_ref = None   # moving target angle for rot_mode="angle"
        self._t_ref = None    # simulation time of the last reference update
        self._t_roll = 0.0
        self._t_cost = 0.0

    # ------------------------------------------------------------------ rollouts
    def _rollout(self, x0, ctrl):
        t0 = time.perf_counter()
        M = ctrl.shape[0]
        init = np.ascontiguousarray(np.tile(x0, (M, 1)))
        ctrl = np.ascontiguousarray(ctrl, dtype=np.float64)
        sens = None
        if self._pool is not None:
            try:
                _, sens = self._pool.rollout(self.pmodel, self.datas, init, ctrl)
            except Exception:
                self._pool = None
        if sens is None and self._multithread:  # MuJoCo >= 3.3 accepts one MjData per thread
            try:
                _, sens = rollout.rollout(self.pmodel, self.datas, init, ctrl)
            except Exception:
                self._multithread = False
        if sens is None:
            _, sens = rollout.rollout(self.pmodel, self.datas[0], init, ctrl)
        self._t_roll += time.perf_counter() - t0
        return sens

    def _cost(self, sens, ctrl, u_prev, lag):
        t0 = time.perf_counter()
        S = total_cost(sens, ctrl, u_prev, self.ref, self.params, self.n_tips, lag)
        self._t_cost += time.perf_counter() - t0
        return S

    def close(self):
        if self._pool is not None:
            try:
                self._pool.close()
            except Exception:
                pass
            self._pool = None

    # ------------------------------------------------------------------ reference
    def _update_reference(self, t_now):
        """Advance psi_ref by omega_des * elapsed time; return the clipped lag psi - psi_ref."""
        yaw = float(yaw_about_z(self.env.cyl_quat()))
        if self.psi is None:
            self.psi = self.psi_ref = yaw
            self._t_ref = t_now
            return 0.0
        self.psi += (yaw - self.psi + np.pi) % (2 * np.pi) - np.pi  # unwrap
        self.psi_ref += self.params.omega_des * (t_now - self._t_ref)
        self._t_ref = t_now
        lag = self.psi - self.psi_ref
        L = self.params.lag_max
        if abs(lag) > L:  # do not let the reference run away while the cylinder is stuck
            lag = float(np.clip(lag, -L, L))
            self.psi_ref = self.psi - lag
        return lag

    # ------------------------------------------------------------------ planning API
    def snapshot(self):
        """Copy of the current plan (knots), e.g. to keep executing it while a new one is computed."""
        return self.opt.U.copy()

    def controls_of(self, U, start, stop):
        """Plant-rate controls of plan U for plant steps start..stop-1 (held after the horizon)."""
        if stop <= start:
            return np.zeros((0, U.shape[-1]))
        t = np.arange(start, stop) * self.plant_dt
        return self.opt.sched.interp(U, t)

    def optimize(self, data):
        """Run the sampling update(s) from the current state. Does not shift the plan."""
        self._t_roll = self._t_cost = 0.0
        x0 = self.env.state()
        u_prev = data.ctrl.copy()
        lag = self._update_reference(data.time)
        for _ in range(self.iterations):
            self.opt.iterate(lambda ctrl: self._rollout(x0, ctrl),
                             lambda sens, ctrl: self._cost(sens, ctrl, u_prev, lag))
        self.history.append(dict(self.opt.last, t=data.time, lag=lag,
                                 t_rollout=self._t_roll, t_cost=self._t_cost))

    def take(self, start, stop):
        """Controls of the new plan for plant steps start..stop-1, then shift the plan by stop steps."""
        u = self.controls_of(self.opt.U, start, stop)
        self.opt.shift(stop * self.plant_dt)
        return u

    def plan(self, data):
        """Ideal (zero-delay) replan: optimize, return the next n_exec controls."""
        self.optimize(data)
        return self.take(0, self.n_exec)
