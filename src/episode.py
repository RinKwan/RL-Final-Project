"""Run one closed-loop episode and log the task metrics."""
import time

import mujoco
import numpy as np


class VideoRecorder:
    """Offscreen renderer. On a headless machine set MUJOCO_GL=egl (or osmesa)."""

    def __init__(self, env, path, fps=30, width=640, height=480):
        self.env, self.path, self.fps = env, path, fps
        self.renderer = mujoco.Renderer(env.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = env.p0
        self.cam.distance = 0.45
        self.cam.azimuth = 135
        self.cam.elevation = -25
        self.frames = []
        self.every = max(1, int(round(1.0 / (fps * env.dt))))

    def maybe_capture(self, step):
        if step % self.every == 0:
            self.renderer.update_scene(self.env.data, camera=self.cam)
            self.frames.append(self.renderer.render().copy())

    def save(self):
        import imageio
        imageio.mimsave(self.path, self.frames, fps=self.fps)


def run_episode(env, planner, duration, seed=None, video=None, stop_after_drop=0.5, verbose=False,
                realtime=False, time_scale=1.0):
    """planner=None holds the grasp (L0 test). Returns a dict of numpy arrays and scalars.

    realtime=False: the simulation waits for the planner (ideal, zero computation delay).
    realtime=True : closed loop in real time. While the planner computes for T seconds of wall-clock
        time, the plant keeps running for T seconds of simulated time on the previous plan; the new
        plan takes over only after that. Replans happen every replan interval, or as soon as the
        previous plan is done if planning is slower than the interval (a missed deadline).
        time_scale multiplies the measured planning time (e.g. 2.0 = pretend the CPU is 2x slower).
    """
    env.reset(seed)
    d, dt = env.data, env.dt
    n_steps = int(round(duration / dt))
    rec = VideoRecorder(env, video) if video else None
    buf = []
    angle = 0.0
    log = {k: [] for k in ("t", "omega_z", "angle", "pos", "tilt", "n_contacts", "ctrl")}
    plan_times, delays = [], []
    t_drop = None
    wall0 = time.perf_counter()
    for k in range(n_steps):
        if planner is not None:
            if not len(buf):
                U_old = planner.snapshot()
                t0 = time.perf_counter()
                planner.optimize(d)
                T = time.perf_counter() - t0
                plan_times.append(T)
                n = planner.n_exec
                if realtime:
                    k = max(1, int(np.ceil(T * time_scale / dt - 1e-9)))  # plant steps that elapse while planning
                    L = max(k, n)
                    buf = list(planner.controls_of(U_old, 0, k)) + list(planner.take(k, L))
                    delays.append(k * dt)
                else:
                    buf = list(planner.take(0, n))
            d.ctrl[:] = buf.pop(0)
        else:
            d.ctrl[:] = env.u_home
        log["ctrl"].append(d.ctrl.copy())
        mujoco.mj_step(env.model, d)
        if not np.all(np.isfinite(d.qpos)):
            t_drop = d.time
            break
        w = env.omega_z()
        angle += w * dt
        log["t"].append(d.time)
        log["omega_z"].append(w)
        log["angle"].append(angle)
        log["pos"].append(env.cyl_pos())
        log["tilt"].append(env.tilt())
        if k % 10 == 0:
            log["n_contacts"].append(len(env.finger_contacts()))
        if rec:
            rec.maybe_capture(k)
        if t_drop is None and env.is_dropped():
            t_drop = d.time
        if t_drop is not None and d.time - t_drop > stop_after_drop:
            break
        if verbose and k % int(round(1.0 / dt)) == 0:
            print(f"t={d.time:5.2f}s  angle={np.rad2deg(angle):7.1f} deg  "
                  f"omega_z={w:+.2f}  contacts={len(env.finger_contacts())}  "
                  f"plan={np.mean(plan_times[-25:]) if plan_times else 0:.3f}s", flush=True)
    if rec:
        rec.save()
    if planner is not None:
        planner.close()
    out = {k: np.asarray(v) for k, v in log.items()}
    turned = -out["angle"][-1] if len(out["angle"]) else 0.0  # clockwise positive
    out.update(
        dropped=t_drop is not None, t_drop=np.nan if t_drop is None else t_drop,
        cw_angle_deg=float(np.rad2deg(turned)),
        success=bool(t_drop is None and np.rad2deg(turned) >= 360.0 and len(out["t"]) >= n_steps),
        plan_time=float(np.mean(plan_times)) if plan_times else 0.0,
        plan_time_p95=float(np.percentile(plan_times, 95)) if plan_times else 0.0,
        plan_times=np.asarray(plan_times),
        deadline_miss=float(np.mean(np.asarray(plan_times) > planner.n_exec * dt)) if plan_times else 0.0,
        realtime=bool(realtime),
        delay_mean=float(np.mean(delays)) if delays else 0.0,
        replans=len(plan_times),
        rollout_time=float(np.mean([h.get("t_rollout", 0.0) for h in planner.history]))
        if planner is not None and planner.history else 0.0,
        cost_time=float(np.mean([h.get("t_cost", 0.0) for h in planner.history]))
        if planner is not None and planner.history else 0.0,
        wall_time=time.perf_counter() - wall0, duration=duration)
    if len(out["ctrl"]) > 1:  # smoothness: mean joint-target rate (rad/s, norm over the 16 joints)
        out["ctrl_rate"] = float(np.mean(np.linalg.norm(np.diff(out["ctrl"], axis=0), axis=1)) / dt)
    else:
        out["ctrl_rate"] = 0.0
    if planner is not None and getattr(planner, "params", None) is not None:
        w_des = planner.params.omega_des
        out["omega_err"] = float(np.mean(np.abs(out["omega_z"] - w_des)))
        n = len(out["t"])
        ref = w_des * out["t"][:n]  # target angle along the episode (rad)
        out["track_rmse_deg"] = float(np.rad2deg(np.sqrt(np.mean((out["angle"][:n] - ref) ** 2)))) if n else np.nan
    return out
