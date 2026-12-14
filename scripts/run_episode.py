"""Run one episode.

Examples
  python scripts/run_episode.py --scene free --planner none            # L0: hold the grasp
  python scripts/run_episode.py --scene hinge --planner mppi --video videos/l1_mppi.mp4
  python scripts/run_episode.py --scene free --planner mppi --set cost.omega_des=-0.3
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.env import Env  # noqa: E402
from src.episode import run_episode  # noqa: E402
from src.planner import SamplingPlanner  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["hinge", "slide", "free"], default="free")
    ap.add_argument("--planner", choices=["mppi", "ps", "cem", "none"], default="mppi")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None, help="save the log as .npz")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--realtime", action="store_true",
                    help="closed loop in real time: the plant keeps moving while the planner computes")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    env = Env(cfg, args.scene)
    print(f"fingertip pad radius from model: {1000 * env.info.tip_radius:.1f} mm")
    planner = None
    if args.planner != "none":
        planner = SamplingPlanner(env, cfg["mppi"], cfg["cost"], mode=args.planner,
                                  seed=0 if args.seed is None else args.seed)
    duration = args.duration or (5.0 if args.planner == "none" else cfg["task"]["duration"])
    if args.video:
        os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
    log = run_episode(env, planner, duration, seed=args.seed, video=args.video, verbose=True,
                      realtime=args.realtime)

    print("\n--- result")
    print(f"scene={args.scene} planner={args.planner} duration={duration}s")
    print(f"clockwise angle : {log['cw_angle_deg']:.1f} deg")
    print(f"dropped         : {log['dropped']}" + (f" at t={log['t_drop']:.2f}s" if log["dropped"] else ""))
    print(f"max drift       : {1000 * np.max(np.linalg.norm(log['pos'] - env.p0, axis=1)):.1f} mm")
    if planner is not None:
        print(f"success (>=360) : {log['success']}")
        print(f"mean |w - w_des|: {log['omega_err']:.3f} rad/s")
        print(f"plan time       : {1000 * log['plan_time']:.1f} ms mean, {1000 * log['plan_time_p95']:.1f} ms p95 "
              f"(rollout {1000 * log['rollout_time']:.1f} ms, cost {1000 * log['cost_time']:.1f} ms); "
              f"deadline {1000 * cfg['mppi']['replan_interval']:.0f} ms")
        print(f"missed deadline : {100 * log['deadline_miss']:.0f}% of replans"
              + (f", mean delay {1000 * log['delay_mean']:.0f} ms (real-time mode)" if args.realtime else ""))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        np.savez(args.out, **{k: v for k, v in log.items()})
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
