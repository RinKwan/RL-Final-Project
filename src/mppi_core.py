"""Sampling-based MPC core (MPPI and Predictive Sampling), independent of MuJoCo.

Notation follows the course: N = horizon steps, M = number of samples,
U_bar = nominal control knots, eps_i = perturbations, S_i = rollout cost.
"""
import time
import numpy as np


class KnotSchedule:
    """Piecewise-linear control over the horizon, defined by K knots."""

    def __init__(self, horizon, n_knots, dt):
        if n_knots < 2:
            raise ValueError("need at least 2 knots")
        self.dt = dt
        self.N = int(round(horizon / dt))
        self.horizon = self.N * dt
        self.tk = np.linspace(0.0, self.horizon, n_knots)
        self.ts = np.arange(self.N) * dt
        self._idx, self._w = self._weights(self.ts)

    def _weights(self, t):
        t = np.clip(t, 0.0, self.horizon)
        idx = np.clip(np.searchsorted(self.tk, t, side="right") - 1, 0, len(self.tk) - 2)
        w = (t - self.tk[idx]) / (self.tk[idx + 1] - self.tk[idx])
        return idx, w

    def interp(self, U, t=None):
        """U: [..., K, nu] -> controls [..., N, nu] (or at times t)."""
        idx, w = (self._idx, self._w) if t is None else self._weights(np.asarray(t, float))
        w = w[:, None]
        return U[..., idx, :] * (1 - w) + U[..., idx + 1, :] * w

    def shift(self, U, dt_shift):
        """Warm start: the same trajectory, advanced by dt_shift (end held constant)."""
        return self.interp(U, self.tk + dt_shift)


def softmin_weights(S, lam, normalize=True):
    """w_i = exp(-(S_i - S_min)/lambda) / sum_j exp(-(S_j - S_min)/lambda).

    With normalize=True the costs are first divided by (S_max - S_min), so lambda
    does not depend on the scale of the cost function.
    """
    S = np.asarray(S, dtype=float)
    s = S - S.min()
    if normalize:
        rng = s.max()
        if rng > 0:
            s = s / rng
    w = np.exp(-s / max(lam, 1e-12))
    return w / w.sum()


class SamplingOptimizer:
    """One iteration = sample, roll out, score, update.

    rollout_fn(controls[M, N, nu]) -> anything that cost_fn understands
    cost_fn(rollout_output, controls) -> S[M]
    mode: "mppi" (weighted average), "ps" (predictive sampling: keep the best sample) or
          "cem" (cross-entropy method: refit mean and std of the sampling distribution to the
          elite fraction of samples, as in DROP)
    """

    def __init__(self, schedule, u_init, ctrl_low, ctrl_high, n_samples=128, sigma=0.15,
                 lam=0.1, mode="mppi", normalize_cost=True, seed=0, groups=None, sigma_other=0.0,
                 elite_frac=0.1, std_min_frac=0.2):
        self.sched = schedule
        self.U = np.tile(np.asarray(u_init, float), (len(schedule.tk), 1))
        self.lo = np.asarray(ctrl_low, float)
        self.hi = np.asarray(ctrl_high, float)
        self.M = int(n_samples)
        self.sigma = np.broadcast_to(np.asarray(sigma, float), self.lo.shape)
        self.lam = lam
        self.mode = mode
        self.normalize = normalize_cost
        self.rng = np.random.default_rng(seed)
        # grouped sampling: each sample perturbs one group (e.g. one finger) with sigma,
        # all other controls with sigma_other
        self.groups = [np.asarray(g, int) for g in groups] if groups else None
        self.sigma_other = float(sigma_other)
        # CEM: per-knot, per-joint standard deviation that adapts to the elites
        self.std = np.tile(self.sigma, (len(schedule.tk), 1))
        self.elite_frac = float(elite_frac)
        self.std_min = std_min_frac * self.sigma
        self.last = {}

    def sample(self):
        K, nu = self.U.shape
        z = self.rng.normal(size=(self.M, K, nu))
        if self.groups:
            scale = np.full((self.M, nu), self.sigma_other)
            pick = self.rng.integers(len(self.groups), size=self.M)
            for i, g in enumerate(pick):
                scale[i, self.groups[g]] = self.sigma[self.groups[g]]
            eps = z * scale[:, None, :]
        elif self.mode == "cem":
            eps = z * self.std
        else:
            eps = z * self.sigma
        eps[0] = 0.0  # keep the current plan as a candidate
        cand = np.clip(self.U[None] + eps, self.lo, self.hi)
        return cand

    def iterate(self, rollout_fn, cost_fn):
        t0 = time.perf_counter()
        cand = self.sample()
        ctrl = self.sched.interp(cand)
        out = rollout_fn(ctrl)
        S = np.asarray(cost_fn(out, ctrl), dtype=float)
        bad = ~np.isfinite(S)
        if bad.any():  # diverged rollouts get a cost worse than every finite one
            S[bad] = (S[~bad].max() + 1e6) if (~bad).any() else 1e9
        if self.mode == "ps":
            self.U = cand[int(np.argmin(S))].copy()
            w = None
        elif self.mode == "cem":
            n_el = max(2, int(round(self.elite_frac * self.M)))
            elites = cand[np.argsort(S)[:n_el]]
            self.U = elites.mean(axis=0)
            self.std = np.clip(elites.std(axis=0), self.std_min, self.sigma)
            w = np.full(n_el, 1.0 / n_el)
        else:
            w = softmin_weights(S, self.lam, self.normalize)
            eps = cand - self.U[None]
            self.U = np.clip(self.U + np.tensordot(w, eps, axes=1), self.lo, self.hi)
        self.last = {
            "S_min": float(S.min()), "S_mean": float(S.mean()), "S_nominal": float(S[0]),
            "ess": float(1.0 / np.sum(w ** 2)) if w is not None else 1.0,
            "time": time.perf_counter() - t0,
        }
        return self.U

    def controls(self, n_steps):
        """First n_steps controls of the current plan."""
        return self.sched.interp(self.U)[:n_steps]

    def shift(self, dt_shift):
        self.U = self.sched.shift(self.U, dt_shift)
        if self.mode == "cem":  # widen the distribution again for the new end of the horizon
            self.std = np.maximum(self.sched.shift(self.std, dt_shift), self.std_min)
