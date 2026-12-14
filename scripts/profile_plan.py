"""Where does planning time go? Times one short hinge episode per speed setting.

  python scripts/profile_plan.py --config config_l1.yaml
  python scripts/profile_plan.py --config config_l1.yaml --duration 3 --planner mppi

Prints mean / 95th-percentile planning time per replan, split into MuJoCo rollouts and the
cost function, and writes results/profile/profile.csv. The real-time deadline is the replan
interval (40 ms).
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import load_config  # noqa: E402
from src.env import Env  # noqa: E402
from src.episode import run_episode  # noqa: E402
from src.planner import SamplingPlanner  # noqa: E402

# name, overrides. Each row adds one change to the previous one where that makes sense.
VARIANTS = [
    ("A  M=128, new threads every replan", ["mppi.samples=128", "mppi.persistent_pool=false"]),
    ("B  M=128, persistent thread pool", ["mppi.samples=128", "mppi.persistent_pool=true"]),
    ("C  M=128, pool, plan step 10 ms", ["mppi.samples=128", "mppi.plan_timestep=0.01"]),
    ("D  M=64,  pool", ["mppi.samples=64"]),
    ("E  M=64,  pool, plan step 10 ms", ["mppi.samples=64", "mppi.plan_timestep=0.01"]),
    ("F  M=32,  pool", ["mppi.samples=32"]),
    ("G  M=32,  pool, plan step 10 ms", ["mppi.samples=32", "mppi.plan_timestep=0.01"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--planner", default="mppi", choices=["mppi", "ps", "cem"])
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    outdir = os.path.join(ROOT, "results", "profile")
    os.makedirs(outdir, exist_ok=True)
    rows = []
    print(f"{'setting':40s} {'mean':>7s} {'p95':>7s} {'rollout':>8s} {'cost':>7s} {'missed':>7s}  (ms)")
    for name, over in VARIANTS:
        cfg = load_config(args.config, list(args.set) + over)
        env = Env(cfg, "hinge")
        planner = SamplingPlanner(env, cfg["mppi"], cfg["cost"], mode=args.planner, seed=0)
        log = run_episode(env, planner, args.duration, seed=0)
        r = dict(setting=name.strip(), samples=cfg["mppi"]["samples"],
                 plan_timestep=cfg["mppi"].get("plan_timestep") or cfg["sim"]["timestep"],
                 persistent_pool=cfg["mppi"].get("persistent_pool", True),
                 plan_ms=round(1000 * log["plan_time"], 1), p95_ms=round(1000 * log["plan_time_p95"], 1),
                 rollout_ms=round(1000 * log["rollout_time"], 1), cost_ms=round(1000 * log["cost_time"], 1),
                 deadline_miss=round(log["deadline_miss"], 3), angle_deg=round(log["cw_angle_deg"], 1))
        rows.append(r)
        print(f"{name:40s} {r['plan_ms']:7.1f} {r['p95_ms']:7.1f} {r['rollout_ms']:8.1f} {r['cost_ms']:7.1f} "
              f"{100 * r['deadline_miss']:6.0f}%", flush=True)
    with open(os.path.join(outdir, "profile.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\ncpu cores: {os.cpu_count()}   saved {os.path.join(outdir, 'profile.csv')}")


if __name__ == "__main__":
    main()
