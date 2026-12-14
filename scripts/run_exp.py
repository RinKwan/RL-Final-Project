"""Batch experiments: planners x seeds, optionally sweeping one parameter.

Examples
  # MPPI vs Predictive Sampling, 10 seeds each
  python scripts/run_exp.py --scene free --planners mppi ps --seeds 10 --tag compare
  # ablation over the number of samples (MPPI only)
  python scripts/run_exp.py --scene free --planners mppi --seeds 5 --sweep mppi.samples=32,64,128,256 --tag samples
"""
import argparse
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from src.config import load_config  # noqa: E402
from src.env import Env  # noqa: E402
from src.episode import run_episode  # noqa: E402
from src.planner import SamplingPlanner  # noqa: E402

FIELDS = ["tag", "scene", "planner", "param", "value", "seed", "success", "cw_angle_deg", "dropped",
          "t_drop", "omega_err", "track_rmse_deg", "ctrl_rate", "plan_time", "plan_time_p95", "deadline_miss", "delay_mean", "realtime",
          "wall_time", "file"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["hinge", "slide", "free"], default="hinge")
    ap.add_argument("--planners", nargs="+", default=["mppi", "ps"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sweep", default=None, help="key=v1,v2,...  e.g. mppi.lambda=0.01,0.1,1")
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--tag", default="exp")
    ap.add_argument("--label", default=None, help="name=value recorded in the summary, e.g. shape=box_r25")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--realtime", action="store_true",
                    help="closed loop in real time: the plant keeps moving while the planner computes")
    args = ap.parse_args()

    settings = [(None, None)]
    if args.sweep:
        key, vals = args.sweep.split("=", 1)
        settings = [(key, v) for v in vals.split(",")]
    lab_key, lab_val = args.label.split("=", 1) if args.label else ("", "")

    outdir = os.path.join(ROOT, "results", args.tag)
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, "summary.csv")
    new = not os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for key, val in settings:
            overrides = list(args.set) + ([f"{key}={val}"] if key else [])
            cfg = load_config(args.config, overrides)
            env = Env(cfg, args.scene)
            duration = args.duration or cfg["task"]["duration"]
            for planner_name in args.planners:
                for seed in range(args.seeds):
                    t0 = time.time()
                    planner = SamplingPlanner(env, cfg["mppi"], cfg["cost"], mode=planner_name, seed=seed)
                    log = run_episode(env, planner, duration, seed=seed, realtime=args.realtime)
                    tagpart = f"{(key or lab_key or 'base').replace('.', '-')}-{val or lab_val}"
                    name = f"{args.scene}_{planner_name}_{tagpart}_s{seed}.npz"
                    np.savez(os.path.join(outdir, name), **log)
                    row = dict(tag=args.tag, scene=args.scene, planner=planner_name, param=key or lab_key,
                               value=val or lab_val, seed=seed, success=log["success"],
                               cw_angle_deg=round(log["cw_angle_deg"], 2), dropped=log["dropped"],
                               t_drop=log["t_drop"], omega_err=round(log.get("omega_err", np.nan), 4),
                               track_rmse_deg=round(log.get("track_rmse_deg", np.nan), 2),
                               ctrl_rate=round(log.get("ctrl_rate", np.nan), 3),
                               plan_time=round(log["plan_time"], 4),
                               plan_time_p95=round(log["plan_time_p95"], 4),
                               deadline_miss=round(log["deadline_miss"], 3),
                               delay_mean=round(log["delay_mean"], 4), realtime=args.realtime,
                               wall_time=round(log["wall_time"], 1),
                               file=name)
                    w.writerow(row)
                    fcsv.flush()
                    print(f"[{key or lab_key or 'base'}={val or lab_val or '-'}] {planner_name} seed {seed}: "
                          f"{log['cw_angle_deg']:.0f} deg, dropped={log['dropped']}, "
                          f"success={log['success']}, plan {1000 * log['plan_time']:.0f} ms "
                          f"(p95 {1000 * log['plan_time_p95']:.0f}), missed {100 * log['deadline_miss']:.0f}% "
                          f"({time.time() - t0:.0f}s)", flush=True)
    print(f"results in {outdir}")


if __name__ == "__main__":
    main()
