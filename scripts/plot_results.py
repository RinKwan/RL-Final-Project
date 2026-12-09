"""Figures and tables for the report from results/<tag>/summary.csv.

  python scripts/plot_results.py results/compare
  python scripts/plot_results.py results/samples
"""
import argparse
import warnings
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"mppi": "#2a6fdb", "ps": "#e0702a", "cem": "#2e9e5b"}
LABELS = {"mppi": "MPPI", "ps": "Predictive Sampling", "cem": "CEM"}
REPLAN = 0.04  # replan interval (s); real-time factor = plan time / replan interval


def _order(vals):
    """Numeric values in numeric order, otherwise keep first-seen order."""
    vals = list(dict.fromkeys(vals))  # unique, first-seen order
    try:
        return sorted(vals, key=float)
    except ValueError:
        return vals


def read(folder):
    with open(os.path.join(folder, "summary.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["success"] = r["success"] == "True"
        r["dropped"] = r["dropped"] == "True"
        for k in ("cw_angle_deg", "omega_err", "plan_time", "t_drop", "track_rmse_deg", "ctrl_rate"):
            r[k] = float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan
    return rows


def angle_vs_time(folder, rows, out):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    groups = defaultdict(list)
    for r in rows:
        if not r["param"]:
            groups[r["planner"]].append(np.load(os.path.join(folder, r["file"])))
    for p, logs in groups.items():
        T = max(len(l["t"]) for l in logs)
        t = next(l["t"] for l in logs if len(l["t"]) == T)
        A = np.full((len(logs), T), np.nan)
        for i, l in enumerate(logs):
            A[i, :len(l["angle"])] = -np.rad2deg(l["angle"])
        m, s = np.nanmean(A, 0), np.nanstd(A, 0)
        ax.plot(t, m, color=COLORS.get(p), label=f"{LABELS.get(p, p)} (n={len(logs)})")
        ax.fill_between(t, m - s, m + s, color=COLORS.get(p), alpha=0.2, lw=0)
    ax.axhline(360, color="k", lw=0.8, ls="--")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("clockwise angle (deg)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("wrote", out)


def sweep_plot(rows, out):
    param = rows[0]["param"]
    vals = _order([r["value"] for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(max(10, 1.6 * len(vals) * 3 / 2), 3.2))
    planners = list(dict.fromkeys(r["planner"] for r in rows))
    for j, p in enumerate(planners):
        sub = [r for r in rows if r["planner"] == p]
        ang = [[r["cw_angle_deg"] for r in sub if r["value"] == v] for v in vals]
        suc = [np.mean([r["success"] for r in sub if r["value"] == v]) for v in vals]
        pt = [np.mean([r["plan_time"] for r in sub if r["value"] == v]) for v in vals]
        x = np.arange(len(vals)) + 0.08 * (j - (len(planners) - 1) / 2)  # side by side
        axes[0].errorbar(x, [np.mean(a) for a in ang], [np.std(a) for a in ang], marker="o",
                         color=COLORS.get(p), label=LABELS.get(p, p), capsize=3)
        axes[1].plot(x, suc, marker="o", color=COLORS.get(p), label=LABELS.get(p, p))
        axes[2].plot(x, pt, marker="o", color=COLORS.get(p), label=LABELS.get(p, p))
    for ax, yl in zip(axes, ["clockwise angle in 20 s (deg)", "success rate", "plan time (s)"]):
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(vals, rotation=20 if not vals[0].replace('.', '').isdigit() else 0)
        ax.set_xlabel(param)
        ax.set_ylabel(yl)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(-0.05, 1.05)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print("wrote", out)


def table(rows):
    keys = list(dict.fromkeys((r["planner"], r["param"], r["value"]) for r in rows))
    print("\n| planner | setting | n | success | cw angle (deg) | drop rate | mean time to drop (s) "
          "| speed error (rad/s) | angle tracking RMSE (deg) | control rate (rad/s) | plan time (s) | real-time factor |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p, k, v in keys:
        sub = [r for r in rows if (r["planner"], r["param"], r["value"]) == (p, k, v)]
        a = np.array([r["cw_angle_deg"] for r in sub])
        td = [r["t_drop"] for r in sub if r["dropped"]]
        print(f"| {LABELS.get(p, p)} | {k + '=' + v if k else 'base'} | {len(sub)} | "
              f"{np.mean([r['success'] for r in sub]):.0%} | {a.mean():.0f} ± {a.std():.0f} | "
              f"{np.mean([r['dropped'] for r in sub]):.0%} | {np.mean(td) if td else float('nan'):.1f} | "
              f"{np.nanmean([r['omega_err'] for r in sub]):.3f} | "
              f"{np.nanmean([r['track_rmse_deg'] for r in sub]):.1f} | {np.nanmean([r['ctrl_rate'] for r in sub]):.2f} | "
              f"{np.mean([r['plan_time'] for r in sub]):.3f} | "
              f"{np.mean([r['plan_time'] for r in sub]) / REPLAN:.1f}x |")


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)  # nanmean of empty columns in old CSVs
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    args = ap.parse_args()
    rows = read(args.folder)
    if any(not r["param"] for r in rows):
        angle_vs_time(args.folder, rows, os.path.join(args.folder, "angle_vs_time.png"))
    with open(os.path.join(args.folder, "table.md"), "w") as f:
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            table(rows)
        f.write(buf.getvalue())
    swept = [r for r in rows if r["param"]]
    if swept:
        sweep_plot(swept, os.path.join(args.folder, f"sweep_{swept[0]['param'].replace('.', '_')}.png"))
    table(rows)


if __name__ == "__main__":
    main()
