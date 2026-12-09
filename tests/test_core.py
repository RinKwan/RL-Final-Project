"""Tests for the MuJoCo-free parts. Run: python -m pytest tests -q"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import geometry as g  # noqa: E402
from src.mppi_core import KnotSchedule, SamplingOptimizer, softmin_weights  # noqa: E402
from src.cost import CostParams, Reference, total_cost, running_cost, dropped_mask  # noqa: E402


def test_quat_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        q = q if q[0] >= 0 else -q
        assert np.allclose(g.mat_to_quat(g.quat_to_mat(q)), q, atol=1e-9)


def test_axis_and_yaw():
    q = g.quat_about_z(0.3)
    assert np.allclose(g.quat_axis_z(q), [0, 0, 1])
    assert np.isclose(g.yaw_about_z(q), 0.3)
    tilt = np.array([np.cos(0.25), np.sin(0.25), 0, 0])  # 0.5 rad about x
    assert np.isclose(g.quat_axis_z(tilt)[2], np.cos(0.5))


def test_palm_down_rotation():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = rng.normal(size=3)
        f = rng.normal(size=3)
        R = g.palm_down_rotation(n, f)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(R), 1)
        assert np.allclose(R @ (n / np.linalg.norm(n)), [0, 0, -1], atol=1e-9)
        fp = f - np.dot(f, n) / np.dot(n, n) * n
        assert np.allclose(R @ (fp / np.linalg.norm(fp)), [1, 0, 0], atol=1e-9)


def test_distance_to_axis():
    pts = np.array([[[0.05, 0, 0.3], [0, -0.02, -1.0]]])
    d = g.distance_to_axis(pts, np.zeros((1, 3)), np.array([[0, 0, 1.0]]))
    assert np.allclose(d, [[0.05, 0.02]])


def test_knot_schedule():
    s = KnotSchedule(horizon=0.4, n_knots=4, dt=0.005)
    assert s.N == 80
    U = np.array([[0.0], [1.0], [2.0], [3.0]])
    u = s.interp(U)
    assert u.shape == (80, 1) and np.isclose(u[0, 0], 0) and np.all(np.diff(u[:, 0]) > 0)
    # shifting a linear ramp by 0.1 s adds 0.1/(0.4/3) to every knot, end held constant
    sh = s.shift(U, 0.1)
    assert np.allclose(sh[:3, 0], U[:3, 0] + 0.75) and np.isclose(sh[3, 0], 3.0)
    batch = s.interp(np.stack([U, 2 * U]))
    assert batch.shape == (2, 80, 1) and np.allclose(batch[1], 2 * u)


def test_softmin_weights():
    w = softmin_weights([3.0, 1.0, 2.0], lam=1e-4)
    assert np.allclose(w, [0, 1, 0])
    w = softmin_weights([3.0, 1.0, 2.0], lam=1e4)
    assert np.allclose(w, 1 / 3, atol=1e-3)
    # normalization makes the weights invariant to cost scale
    assert np.allclose(softmin_weights([1, 2, 5], 0.3), softmin_weights([10, 20, 50], 0.3))


def _toy_problem(target):
    """Double integrator x'' = u; drive position to target. 'Sensors' = positions."""
    dt = 0.01

    def rollout_fn(ctrl):
        v = np.cumsum(ctrl[..., 0], axis=-1) * dt
        x = np.cumsum(v, axis=-1) * dt
        return x

    def cost_fn(x, ctrl):
        return np.sum((x - target) ** 2, axis=-1) + 1e-4 * np.sum(ctrl[..., 0] ** 2, axis=-1)

    return dt, rollout_fn, cost_fn


def test_mppi_and_ps_reduce_cost():
    for mode in ("mppi", "ps"):
        dt, rollout_fn, cost_fn = _toy_problem(target=1.0)
        sched = KnotSchedule(horizon=1.0, n_knots=4, dt=dt)
        opt = SamplingOptimizer(sched, u_init=[0.0], ctrl_low=[-20.0], ctrl_high=[20.0],
                                n_samples=64, sigma=2.0, lam=0.1, mode=mode, seed=0)
        c0 = cost_fn(rollout_fn(sched.interp(opt.U)[None]), sched.interp(opt.U)[None])[0]
        for _ in range(60):
            opt.iterate(rollout_fn, cost_fn)
        c1 = cost_fn(rollout_fn(sched.interp(opt.U)[None]), sched.interp(opt.U)[None])[0]
        assert c1 < 0.3 * c0, (mode, c0, c1)  # reaching x=1 from rest has a cost floor near 0.16*c0
        assert np.all(opt.U <= 20) and np.all(opt.U >= -20)


def test_mppi_respects_bounds_and_nominal_candidate():
    dt, rollout_fn, cost_fn = _toy_problem(target=100.0)  # unreachable: pushes to the bound
    sched = KnotSchedule(horizon=0.5, n_knots=3, dt=dt)
    opt = SamplingOptimizer(sched, [0.0], [-1.0], [1.0], n_samples=32, sigma=0.5, seed=1)
    for _ in range(40):
        opt.iterate(rollout_fn, cost_fn)
    assert np.all(opt.U <= 1.0 + 1e-12) and opt.U[:-1].mean() > 0.8  # the last knot only shapes the final step


def _fake_sensors(M, N, n_tips, omega, z_drop=0.0, r=0.03):
    sens = np.zeros((M, N, 10 + 3 * n_tips))
    sens[..., 2] = 0.3 - z_drop
    sens[..., 3] = 1.0
    sens[..., 9] = omega
    ang = np.linspace(0, 2 * np.pi, n_tips, endpoint=False)
    for k, a in enumerate(ang):
        sens[..., 10 + 3 * k: 13 + 3 * k] = [r * np.cos(a), r * np.sin(a), 0.3]
    return sens


def test_cost_prefers_clockwise_and_penalizes_drop():
    p = CostParams(omega_des=-0.5)
    ref = Reference(p0=np.array([0, 0, 0.3]), u_home=np.zeros(16))
    ctrl = np.zeros((1, 20, 16))
    cw = total_cost(_fake_sensors(1, 20, 4, -0.5), ctrl, np.zeros(16), ref, p, 4)
    ccw = total_cost(_fake_sensors(1, 20, 4, +0.5), ctrl, np.zeros(16), ref, p, 4)
    dropped = total_cost(_fake_sensors(1, 20, 4, -0.5, z_drop=0.05), ctrl, np.zeros(16), ref, p, 4)
    assert cw[0] < ccw[0] < dropped[0]
    assert np.isclose(cw[0], 0.0)


def test_contact_term_allows_one_lifted_finger():
    p = CostParams()
    ref = Reference(p0=np.array([0, 0, 0.3]), u_home=np.zeros(16))
    ctrl = np.zeros((1, 5, 16))
    s = _fake_sensors(1, 5, 4, p.omega_des)
    lifted = s.copy()
    lifted[..., 10:13] *= 3.0  # move one fingertip 6 cm out
    a = running_cost(s, ctrl, np.zeros(16), ref, p, 4)
    b = running_cost(lifted, ctrl, np.zeros(16), ref, p, 4)
    assert np.allclose(a, b)            # one finger off: no penalty with n_contact=3
    lifted[..., 13:16] *= 3.0           # two fingers off: penalized
    c = running_cost(lifted, ctrl, np.zeros(16), ref, p, 4)
    assert np.all(c > a)


def test_drop_mask_tilt():
    p = CostParams()
    q = np.array([np.cos(np.deg2rad(25)), np.sin(np.deg2rad(25)), 0, 0])  # 50 deg tilt
    assert dropped_mask(np.array([0, 0, 0.3]), q, np.array([0, 0, 0.3]), p)
    assert not dropped_mask(np.array([0, 0, 0.3]), np.array([1.0, 0, 0, 0]), np.array([0, 0, 0.3]), p)


def test_surface_gap_finite_cylinder_and_tip_radius():
    from src.cost import surface_gap
    p = CostParams(radius=0.03, half_height=0.05, tip_radius=0.01)
    pos, axis = np.zeros((1, 3)), np.array([[0, 0, 1.0]])
    tips = np.array([[[0.04, 0, 0.0],      # pad touching the side
                      [0.06, 0, 0.0],      # 2 cm away from the side
                      [0.03, 0, 0.09],     # at the radius but 3 cm beyond the top end
                      [0.0, 0, -0.06]]])   # pad touching the bottom face
    g = surface_gap(tips, pos, axis, p)
    assert np.allclose(g, [[0.0, 0.02, 0.03, 0.0]], atol=1e-9)


def test_angle_tracking_cost_penalizes_stalling():
    p = CostParams(rot_mode="angle", w_rot=0.0, w_track=10.0, omega_des=-0.5, dt=0.01)
    ref = Reference(p0=np.array([0, 0, 0.3]), u_home=np.zeros(16), hinge=True)
    ctrl = np.zeros((1, 40, 16))
    on_track = total_cost(_fake_sensors(1, 40, 4, -0.5), ctrl, np.zeros(16), ref, p, 4, lag0=0.0)
    stalled = total_cost(_fake_sensors(1, 40, 4, 0.0), ctrl, np.zeros(16), ref, p, 4, lag0=0.0)
    behind = total_cost(_fake_sensors(1, 40, 4, 0.0), ctrl, np.zeros(16), ref, p, 4, lag0=0.3)
    catch_up = total_cost(_fake_sensors(1, 40, 4, -1.0), ctrl, np.zeros(16), ref, p, 4, lag0=0.3)
    assert on_track[0] < stalled[0] < behind[0]
    assert catch_up[0] < behind[0]   # when behind, rotating faster than omega_des pays off


def test_finger_wise_sampling_perturbs_one_group():
    sched = KnotSchedule(horizon=0.2, n_knots=3, dt=0.01)
    groups = [[0, 1], [2, 3], [4, 5]]
    opt = SamplingOptimizer(sched, np.zeros(6), -np.ones(6) * 10, np.ones(6) * 10, n_samples=200,
                            sigma=0.5, groups=groups, sigma_other=0.0, seed=3)
    eps = opt.sample() - opt.U[None]
    moved = np.abs(eps).max(axis=1) > 0          # [M, nu]
    for i in range(1, 200):                       # sample 0 is the nominal plan
        active = [g for g in groups if moved[i, g].any()]
        assert len(active) == 1
    assert not moved[0].any()


def test_one_sided_vertical_cost():
    p = CostParams(pos_z_one_sided=True, w_rot=0.0)
    ref = Reference(p0=np.array([0, 0, 0.3]), u_home=np.zeros(16))
    ctrl = np.zeros((1, 5, 16))
    up = _fake_sensors(1, 5, 4, 0.0, z_drop=-0.02)    # pushed 2 cm up
    down = _fake_sensors(1, 5, 4, 0.0, z_drop=0.02)   # slid 2 cm down
    level = _fake_sensors(1, 5, 4, 0.0)
    a, b, c = (running_cost(x, ctrl, np.zeros(16), ref, p, 4) for x in (up, down, level))
    assert np.allclose(a, c) and np.all(b > c)


def test_cem_reduces_cost_and_adapts_std():
    dt, rollout_fn, cost_fn = _toy_problem(target=1.0)
    sched = KnotSchedule(horizon=1.0, n_knots=4, dt=dt)
    opt = SamplingOptimizer(sched, [0.0], [-20.0], [20.0], n_samples=64, sigma=2.0, mode="cem", seed=0)
    c0 = cost_fn(rollout_fn(sched.interp(opt.U)[None]), sched.interp(opt.U)[None])[0]
    for _ in range(60):
        opt.iterate(rollout_fn, cost_fn)
    c1 = cost_fn(rollout_fn(sched.interp(opt.U)[None]), sched.interp(opt.U)[None])[0]
    assert c1 < 0.3 * c0
    assert np.all(opt.std <= 2.0 + 1e-12) and np.all(opt.std >= 0.4 - 1e-12)
