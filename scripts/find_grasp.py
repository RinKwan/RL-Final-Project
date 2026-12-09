"""Search for a stable palm-down grasp and save it to results/grasp.json.

For each candidate finger pose and cylinder position:
  1. gravity off, fingers open, cylinder placed near the fingertip centroid
  2. close the fingers onto the cylinder, let it settle
  3. gravity on, hold for a few seconds
  4. apply random control perturbations (like MPPI's sampling noise) for a while
A grasp is valid if, after step 3, the cylinder drifted < 1 cm, tilts < 10 deg and the
thumb plus at least two fingers touch it, and in step 4 it stays within perturb_max_drift.
Grasps with four fingers in contact are preferred (one finger can then lift for gaiting).
"""
import argparse
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.geometry import quat_axis_z  # noqa: E402
from src.scene import build_model  # noqa: E402


def tip_centroid(model, info, u):
    d = mujoco.MjData(model)
    d.qpos[info.act_qadr] = u
    mujoco.mj_kinematics(model, d)
    ids = [model.site(f"tip{i}").id for i in range(info.n_tips)]
    return d.site_xpos[ids].mean(0)


def cylinder_contacts(d, info):
    """Geoms currently touching the cylinder."""
    obj = info.obj_geoms
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = (c.geom[0], c.geom[1]) if hasattr(c, "geom") else (c.geom1, c.geom2)
        if g1 in obj and g2 not in obj:
            out.append(int(g2))
        elif g2 in obj and g1 not in obj:
            out.append(int(g1))
    return out


def touching_fingers(model, d, info):
    return {info.finger_of_geom(o) for o in cylinder_contacts(d, info) if info.finger_of_geom(o) >= 0}


def trial(model, info, u_open, u_grasp, center, gs, drop_height):
    d = mujoco.MjData(model)
    qa = model.jnt_qposadr[model.body_jntadr[info.cyl_body]]
    d.qpos[info.act_qadr] = u_open
    d.qpos[qa:qa + 3] = center
    d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
    d.ctrl[:] = u_open
    g_saved = model.opt.gravity.copy()
    model.opt.gravity[:] = 0
    try:
        mujoco.mj_forward(model, d)
        if cylinder_contacts(d, info):
            return None  # cylinder starts inside the hand
        dt = model.opt.timestep
        n_close = int(gs["close_time"] / dt)
        for k in range(n_close):
            d.ctrl[:] = u_open + (k + 1) / n_close * (u_grasp - u_open)
            mujoco.mj_step(model, d)
        for _ in range(int(gs["settle_time"] / dt)):
            mujoco.mj_step(model, d)
        p_settled = d.xpos[info.cyl_body].copy()
        model.opt.gravity[:] = g_saved
        for _ in range(int(gs["hold_time"] / dt)):
            mujoco.mj_step(model, d)
            if not np.all(np.isfinite(d.qpos)):
                return None
        # snapshot of the settled grasp (this is what gets saved)
        p = d.xpos[info.cyl_body].copy()
        tilt = float(np.arccos(np.clip(quat_axis_z(d.xquat[info.cyl_body])[2], -1, 1)))
        fingers = touching_fingers(model, d, info)
        drift = float(np.linalg.norm(p - p_settled))
        snap = dict(hand_qpos=d.qpos[info.act_qadr].tolist(), obj_qpos=d.qpos[qa:qa + 7].tolist(),
                    center=p.tolist())
        # robustness: random control perturbations like the ones MPPI applies
        rng = np.random.default_rng(0)
        sig = gs.get("perturb_sigma", 0.0)
        n_hold = int(round(gs.get("perturb_interval", 0.04) / dt))
        worst = 0.0
        for k in range(int(gs.get("perturb_time", 0.0) / dt)):
            if k % n_hold == 0:
                noise = rng.normal(0, sig, model.nu)
                if gs.get("perturb_mode", "all") == "finger":  # one finger at a time, like finger-wise MPPI
                    noise = np.where(info.act_finger == rng.integers(len(info.fingers)), noise, 0.0)
                d.ctrl[:] = np.clip(u_grasp + noise, info.ctrl_lo, info.ctrl_hi)
            mujoco.mj_step(model, d)
            if not np.all(np.isfinite(d.qpos)):
                return None
            worst = max(worst, float(np.linalg.norm(d.xpos[info.cyl_body] - p)))
        p_end = d.xpos[info.cyl_body]
        tilt_end = float(np.arccos(np.clip(quat_axis_z(d.xquat[info.cyl_body])[2], -1, 1)))
    finally:
        model.opt.gravity[:] = g_saved
    robust = bool(p_end[2] > p[2] - drop_height and worst < gs.get("perturb_max_drift", 0.015)
                  and tilt_end < np.deg2rad(20))
    valid = (drift < 0.01 and tilt < np.deg2rad(10) and len(fingers) >= 3 and info.thumb in fingers)
    return dict(valid=bool(valid and robust), held=bool(valid), robust=robust, drift=drift, tilt=tilt,
                perturb_drift=worst, n_fingers=len(fingers),
                score=drift + 0.5 * worst + 0.02 * tilt - 0.01 * len(fingers), **snap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. hand.kp_scale=3")
    ap.add_argument("--quick", action="store_true", help="smaller grid")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    gs = cfg["grasp_search"]
    model, info = build_model(cfg, "free")
    print(f"hand: {model.nu} actuators, {info.n_tips} fingertips, thumb = finger {info.thumb}, "
          f"palm body '{info.palm_name}'")

    grid_pose = list(itertools.product(gs["alpha_f"], gs["alpha_th"], gs["alpha_th0"]))
    offs = list(itertools.product(gs["offset_xy"], gs["offset_xy"], gs["offset_z"]))
    if args.quick:
        grid_pose, offs = grid_pose[::3], [o for o in offs if o[0] == 0 or o[1] == 0][::2]
    total = len(grid_pose) * len(offs)
    print(f"trying {total} grasps ...")

    best, best_any, n_valid, n_done, n_held, n_four = None, None, 0, 0, 0, 0
    for af, ath, ath0 in grid_pose:
        u_grasp = info.pose(af, ath, ath0)
        u_open = info.pose(0.05, 0.05, ath0)
        c0 = tip_centroid(model, info, u_grasp)
        for off in offs:
            n_done += 1
            res = trial(model, info, u_open, u_grasp, c0 + np.array(off), gs, cfg["task"]["drop_height"])
            if res is None:
                continue
            res.update(alpha_f=af, alpha_th=ath, alpha_th0=ath0, offset=list(off), ctrl=u_grasp.tolist())
            if best_any is None or res["score"] < best_any["score"]:
                best_any = res
            n_held += res["held"]
            if res["valid"]:
                n_valid += 1
                n_four += res["n_fingers"] >= 4
                if best is None or res["score"] < best["score"]:
                    best = res
            if n_done % 50 == 0:
                print(f"  {n_done}/{total}  valid so far: {n_valid}", flush=True)

    chosen = best or best_any
    if chosen is None:
        sys.exit("No usable grasp found. Check the scene with scripts/view_scene.py.")
    if best is None:
        print("WARNING: no grasp met all criteria; saving the best attempt. "
              "Try --set hand.kp_scale=3 or a lighter cylinder (cylinder.mass=0.03).")
    os.makedirs(os.path.dirname(cfg["grasp_file"]), exist_ok=True)
    with open(cfg["grasp_file"], "w") as f:
        json.dump(chosen, f, indent=2)
    print(f"held under gravity: {n_held}/{total}; also robust to perturbations: {n_valid} "
          f"({n_four} of them with 4 fingers)")
    print(f"Saved {cfg['grasp_file']}: drift={chosen['drift']*1000:.1f} mm, "
          f"perturbation drift={chosen['perturb_drift']*1000:.1f} mm, "
          f"tilt={np.rad2deg(chosen['tilt']):.1f} deg, fingers={chosen['n_fingers']}, "
          f"alpha_f={chosen['alpha_f']}, alpha_th={chosen['alpha_th']}, alpha_th0={chosen['alpha_th0']}")


if __name__ == "__main__":
    main()
