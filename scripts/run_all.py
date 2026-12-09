"""Run all final experiments (hinge scene, L1 settings) and make the figures.

  python scripts/run_all.py                 # everything (about 2 hours on one laptop)
  python scripts/run_all.py --only E1 E3    # just some groups (split across team members)
  python scripts/run_all.py --seeds 3       # quicker, fewer seeds

Groups
  E1  method comparison: MPPI vs Predictive Sampling vs CEM
  E2  MPPI parameter sweeps: samples M, temperature lambda, noise sigma, horizon H
  E3  generalization to other shapes and sizes (each gets its own grasp search)
  E4  cost-function ablation
Results go to results/<tag>/ (summary.csv, table.md, figures). Finished runs are not
repeated: delete results/<tag>/ to redo a group.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
CFG = "config_l1.yaml"

SWEEPS = {
    "E2_samples": "mppi.samples=32,64,128,256",
    "E2_lambda": "mppi.lambda=0.01,0.1,1.0",
    "E2_sigma": "mppi.sigma=0.05,0.1,0.15,0.25",
    "E2_horizon": "mppi.horizon=0.2,0.4,0.6",
}

# name -> overrides. radius = cylinder radius, or distance from the axis to a face for prisms
SHAPES = {
    "cyl_r30": [],  # the L1 cylinder, uses results/grasp.json
    "cyl_r25": ["cylinder.radius=0.025"],
    "cyl_r35": ["cylinder.radius=0.035"],
    "box_r25": ["cylinder.shape=box", "cylinder.radius=0.025"],
    "hex_r28": ["cylinder.shape=hexagon", "cylinder.radius=0.028"],
}

ABLATIONS = {
    "full": [],
    "velocity_cost": ["cost.rot_mode=velocity", "cost.w_rot=1.0"],
    "contact_3": ["cost.n_contact=3"],
    "weak_home": ["cost.w_home=0.01"],
    "no_contact": ["cost.w_contact=0"],
}


def run(cmd):
    print("\n>>> " + " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT)
    print(f"<<< done in {time.time() - t0:.0f}s (exit {r.returncode})", flush=True)
    return r.returncode == 0


def done(tag, planner, param, value, seeds):
    """Number of finished runs for this setting (so a restarted script skips them)."""
    path = os.path.join(ROOT, "results", tag, "summary.csv")
    if not os.path.isfile(path):
        return False
    with open(path) as f:
        n = sum(1 for r in csv.DictReader(f)
                if r["planner"] == planner and r["param"] == param and r["value"] == value)
    return n >= seeds


def exp(tag, planners, seeds, extra=(), sweep=None, label=None):
    if sweep is None:
        lk, lv = label.split("=", 1) if label else ("", "")
        planners = [p for p in planners if not done(tag, p, lk, lv, seeds)]
        if not planners:
            print(f"skip {tag} {label or ''}: already done")
            return
    cmd = [PY, "scripts/run_exp.py", "--scene", "hinge", "--config", CFG, "--seeds", str(seeds),
           "--tag", tag, "--planners", *planners]
    if sweep:
        cmd += ["--sweep", sweep]
    if label:
        cmd += ["--label", label]
    if extra:
        cmd += ["--set", *extra]
    run(cmd)


def plot(tag):
    run([PY, "scripts/plot_results.py", os.path.join("results", tag)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["E1", "E2", "E3", "E4"])
    ap.add_argument("--seeds", type=int, default=None, help="override the number of seeds")
    args = ap.parse_args()
    t0 = time.time()

    if "E1" in args.only:
        exp("E1_methods", ["mppi", "ps", "cem"], args.seeds or 10)
        plot("E1_methods")

    if "E2" in args.only:
        for tag, sweep in SWEEPS.items():
            key = sweep.split("=")[0]
            if all(done(tag, "mppi", key, v, args.seeds or 5) for v in sweep.split("=")[1].split(",")):
                print(f"skip {tag}: already done")
            else:
                exp(tag, ["mppi"], args.seeds or 5, sweep=sweep)
            plot(tag)

    if "E3" in args.only:
        for name, ov in SHAPES.items():
            grasp = "results/grasp.json" if name == "cyl_r30" else f"results/grasp_{name}.json"
            ov = ov + [f"grasp_file={grasp}"]
            if not os.path.isfile(os.path.join(ROOT, grasp)):
                run([PY, "scripts/find_grasp.py", "--config", CFG, "--set", *ov,
                     "grasp_search.perturb_time=0"])
            exp("E3_shapes", ["mppi", "ps"], args.seeds or 5, extra=ov, label=f"shape={name}")
        plot("E3_shapes")

    if "E4" in args.only:
        for name, ov in ABLATIONS.items():
            exp("E4_ablation", ["mppi"], args.seeds or 5, extra=ov, label=f"variant={name}")
        plot("E4_ablation")

    print(f"\nall done in {(time.time() - t0) / 60:.0f} min. Tables: results/*/table.md")


if __name__ == "__main__":
    main()
