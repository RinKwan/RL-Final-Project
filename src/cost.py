"""Running cost for a batch of rollouts (pure numpy).

The rollout returns sensor data with this layout per time step (see scene.py):
  [0:3]   cylinder position (world)
  [3:7]   cylinder quaternion (w, x, y, z)
  [7:10]  cylinder angular velocity (world frame)
  [10:]   fingertip positions, 3 per fingertip (world)
"""
from dataclasses import dataclass
import numpy as np

from .geometry import quat_axis_z

POS, QUAT, ANGVEL, TIPS = slice(0, 3), slice(3, 7), slice(7, 10), 10


@dataclass
class CostParams:
    omega_des: float = -0.5      # rad/s, negative = clockwise seen from above
    w_rot: float = 1.0
    w_pos: float = 1000.0        # horizontal position error
    w_pos_z: float = 3000.0      # vertical position error (palm-down: sliding out)
    pos_z_one_sided: bool = False  # only penalize sliding DOWN (pushing up against the palm is fine)
    w_up: float = 20.0
    w_contact: float = 10.0
    n_contact: int = 3           # how many fingertips must stay on the surface
    contact_margin: float = 0.005    # allowed gap between fingertip surface and cylinder surface
    rot_one_sided: bool = False      # only penalize rotating slower than omega_des
    rot_mode: str = "velocity"       # "velocity": (w_z - w_des)^2 ; "angle": track psi_ref(t) = psi0 + w_des t
    w_track: float = 10.0            # weight on (psi - psi_ref)^2 in "angle" mode (rad^2)
    lag_max: float = 0.5             # max |psi - psi_ref| carried between replans (rad)
    dt: float = 0.005                # simulation timestep (set by the planner)
    w_drop: float = 100.0
    w_home: float = 0.01
    w_smooth: float = 0.1
    w_terminal: float = 1.0      # extra weight on the last step's position/upright terms
    drop_height: float = 0.03
    drop_tilt_deg: float = 45.0
    radius: float = 0.03
    half_height: float = 0.05
    tip_radius: float = 0.0          # fingertip pad radius (set from the model)

    @classmethod
    def from_dict(cls, d, **over):
        keys = cls.__dataclass_fields__.keys()
        kw = {k: v for k, v in dict(d or {}, **over).items() if k in keys}
        return cls(**kw)


@dataclass
class Reference:
    p0: np.ndarray               # grasp position of the cylinder centre
    u_home: np.ndarray           # grasp control
    hinge: bool = False          # on the hinge the cylinder cannot move or drop


def unpack(sens, n_tips):
    pos = sens[..., POS]
    quat = sens[..., QUAT]
    angvel = sens[..., ANGVEL]
    tips = sens[..., TIPS:TIPS + 3 * n_tips].reshape(sens.shape[:-1] + (n_tips, 3))
    return pos, quat, angvel, tips


def surface_gap(tips, pos, axis, params):
    """Distance from each fingertip pad surface to the finite cylinder surface (0 if touching)."""
    d = tips - pos[..., None, :]
    a = axis[..., None, :]
    along = np.sum(d * a, axis=-1)
    radial = np.linalg.norm(d - along[..., None] * a, axis=-1)
    rad_out = np.maximum(radial - params.radius, 0.0)
    ax_out = np.maximum(np.abs(along) - params.half_height, 0.0)
    return np.maximum(np.sqrt(rad_out ** 2 + ax_out ** 2) - params.tip_radius, 0.0)


def dropped_mask(pos, quat, p0, params):
    """True where the cylinder counts as dropped (fell drop_height or tilted too much)."""
    az = quat_axis_z(quat)[..., 2]
    fell = pos[..., 2] < p0[2] - params.drop_height
    tilted = az < np.cos(np.deg2rad(params.drop_tilt_deg))
    return fell | tilted


def running_cost(sens, ctrl, u_prev, ref: Reference, params: CostParams, n_tips, lag0=0.0):
    """Per-step cost, shape [M, N].

    lag0: current angle error psi - psi_ref (rad), used in "angle" mode.

    sens: [M, N, nsensor] rollout sensor data
    ctrl: [M, N, nu] the controls that produced it
    u_prev: [nu] control applied just before the rollout (for smoothness)
    """
    pos, quat, angvel, tips = unpack(sens, n_tips)
    e = angvel[..., 2] - params.omega_des
    if params.rot_one_sided:          # omega_des < 0: only "not clockwise enough" costs
        e = np.maximum(e, 0.0)
    c = params.w_rot * e ** 2
    if params.rot_mode == "angle":
        # predicted tracking error of the yaw angle over the horizon
        err = lag0 + np.cumsum((angvel[..., 2] - params.omega_des) * params.dt, axis=-1)
        if params.rot_one_sided:
            err = np.maximum(err, 0.0)
        c = c + params.w_track * err ** 2

    if not ref.hinge:
        dp = pos - ref.p0
        dz = np.minimum(dp[..., 2], 0.0) if params.pos_z_one_sided else dp[..., 2]
        c = c + params.w_pos * (dp[..., 0] ** 2 + dp[..., 1] ** 2) + params.w_pos_z * dz ** 2
        axis = quat_axis_z(quat)
        c = c + params.w_up * (1.0 - axis[..., 2])
    else:
        axis = quat_axis_z(quat)

    # fingertips: the n_contact closest tips should be on the surface (allows one to lift)
    gap = np.maximum(surface_gap(tips, pos, axis, params) - params.contact_margin, 0.0)
    k = min(params.n_contact, n_tips)
    c = c + params.w_contact * np.sort(gap, axis=-1)[..., :k].sum(-1)

    if not ref.hinge:
        drop = np.maximum.accumulate(dropped_mask(pos, quat, ref.p0, params), axis=-1)
        c = c + params.w_drop * drop

    c = c + params.w_home * np.sum((ctrl - ref.u_home) ** 2, axis=-1)
    du = np.diff(ctrl, axis=-2, prepend=np.broadcast_to(u_prev, ctrl[..., :1, :].shape))
    c = c + params.w_smooth * np.sum(du ** 2, axis=-1)
    return c


def total_cost(sens, ctrl, u_prev, ref, params, n_tips, lag0=0.0):
    """S_i = sum over the horizon of the running cost (+ terminal emphasis), shape [M]."""
    c = running_cost(sens, ctrl, u_prev, ref, params, n_tips, lag0)
    S = c.sum(axis=-1)
    if params.w_terminal and not ref.hinge:
        pos, quat, _, _ = unpack(sens[:, -1], n_tips)
        dp = pos - ref.p0
        dz = np.minimum(dp[..., 2], 0.0) if params.pos_z_one_sided else dp[..., 2]
        S = S + params.w_terminal * c.shape[-1] * (
            params.w_pos * (dp[..., 0] ** 2 + dp[..., 1] ** 2) + params.w_pos_z * dz ** 2)
    return S
