"""Report figures from results/ (run from the folder that contains results/)."""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figs"
os.makedirs(OUT, exist_ok=True)

C = {"mppi": "#257de0", "ps": "#f47230", "cem": "#00b894"}
NAME = {"mppi": "MPPI", "ps": "Predictive Sampling", "cem": "CEM"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def rows(tag):
    with open(os.path.join(RES, tag, "summary.csv")) as f:
        out = list(csv.DictReader(f))
    for r in out:
        r["success"] = r["success"] == "True"
        for k in ("cw_angle_deg", "track_rmse_deg", "ctrl_rate", "plan_time"):
            r[k] = float(r[k])
    return out


def group(rs, **kw):
    return [r for r in rs if all(r[k] == v for k, v in kw.items())]


def stat(rs, k):
    a = np.array([r[k] for r in rs])
    return a.mean(), a.std()


# ---------------------------------------------------------------- Fig: E1 angle vs time
def fig_e1():
    rs = rows("E1_methods")
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for p in ("ps", "cem", "mppi"):
        logs = [np.load(os.path.join(RES, "E1_methods", r["file"])) for r in group(rs, planner=p)]
        T = min(len(l["t"]) for l in logs)
        t = logs[0]["t"][:T]
        A = np.stack([-np.rad2deg(l["angle"][:T]) for l in logs])
        m, s = A.mean(0), A.std(0)
        ax.fill_between(t, m - s, m + s, color=C[p], alpha=0.15, lw=0)
        ax.plot(t, m, color=C[p], lw=2, label=f"{NAME[p]} (n={len(logs)})")
    if os.path.isdir(os.path.join(RES, "E5_tuned")):
        tr = [r for r in rows("E5_tuned") if r["value"] == ""]
        logs = [np.load(os.path.join(RES, "E5_tuned", r["file"])) for r in tr]
        T = min(len(l["t"]) for l in logs)
        A = np.stack([-np.rad2deg(l["angle"][:T]) for l in logs])
        ax.plot(logs[0]["t"][:T], A.mean(0), color="#0f4a96", lw=2, ls="--",
                label=f"MPPI, σ=0.05 (n={len(logs)})")
    ax.plot([0, 20], [0, np.rad2deg(0.5 * 20)], color=INK2, lw=1, ls=":", label="target 0.5 rad/s")
    ax.axhline(360, color=INK, lw=0.8, ls="--")
    ax.text(19.8, 368, "360°", color=INK, fontsize=8, ha="right")
    ax.set_xlim(0, 20)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("clockwise angle (deg)")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(os.path.join(OUT, "fig_e1_angle.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig: tracking vs smoothness
def fig_tradeoff():
    e1 = rows("E1_methods")
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    pts = []
    for tag, key in (("E2_lambda", "mppi.lambda"), ("E2_sigma", "mppi.sigma"), ("E2_samples", "mppi.samples")):
        rs = rows(tag)
        for v in dict.fromkeys(r["value"] for r in rs):
            g = group(rs, value=v)
            pts.append((stat(g, "ctrl_rate")[0], stat(g, "track_rmse_deg")[0],
                        f"{key.split('.')[1].replace('lambda', 'λ').replace('sigma', 'σ').replace('samples', 'M')}={v}",
                        np.mean([r["success"] for r in g])))
    defaults = {"λ=0.1", "σ=0.15", "M=128", "σ=0.05"}  # identical to the MPPI (E1) default point
    offs = {"σ=0.1": (5, -11)}
    for x, y, lab, suc in pts:
        if lab in defaults:
            continue
        ax.scatter(x, y, s=34, color=C["mppi"], edgecolor="white", linewidth=1.2, zorder=3,
                   marker="o" if suc == 1 else "X")
        ax.annotate(lab, (x, y), xytext=offs.get(lab, (4, 3)), textcoords="offset points", fontsize=7,
                    color=INK2)
    for p in ("mppi", "ps", "cem"):
        g = group(e1, planner=p)
        x, y = stat(g, "ctrl_rate")[0], stat(g, "track_rmse_deg")[0]
        ax.scatter(x, y, s=90, color=C[p], edgecolor="white", linewidth=1.5, zorder=4, marker="D")
        xt = {"mppi": (7, 4), "ps": (-6, 9), "cem": (-8, 8)}[p]
        ax.annotate(NAME[p] + (" (default)" if p == "mppi" else ""), (x, y), xytext=xt,
                    textcoords="offset points", fontsize=8, color=INK, fontweight="bold",
                    ha="right" if p in ("ps", "cem") else "left")
    if os.path.isdir(os.path.join(RES, "E5_tuned")):
        tr = [r for r in rows("E5_tuned") if r["value"] == ""]
        x, y = stat(tr, "ctrl_rate")[0], stat(tr, "track_rmse_deg")[0]
        ax.scatter(x, y, s=90, color="#0f4a96", edgecolor="white", linewidth=1.5, zorder=5, marker="D")
        ax.annotate("MPPI σ=0.05 (tuned)", (x, y), xytext=(7, -12), textcoords="offset points",
                    fontsize=8, color=INK, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("finger control rate (rad/s, log)  ← smoother")
    ax.set_ylabel("angle tracking RMSE (deg, log)  ← more accurate")
    ax.scatter([], [], marker="o", color=C["mppi"], label="MPPI sweep, 5/5 success")
    ax.scatter([], [], marker="X", color=C["mppi"], label="MPPI sweep, < 5/5 success")
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(os.path.join(OUT, "fig_tradeoff.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig: sweeps
def fig_sweeps():
    specs = [("E2_samples", "samples M"), ("E2_lambda", "temperature λ"),
             ("E2_sigma", "noise σ (rad)"), ("E2_horizon", "horizon H (s)")]
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 4.0), sharey="row")
    for j, (tag, lab) in enumerate(specs):
        rs = rows(tag)
        vals = sorted(dict.fromkeys(r["value"] for r in rs), key=float)
        x = np.arange(len(vals))
        a = [stat(group(rs, value=v), "cw_angle_deg") for v in vals]
        c = [stat(group(rs, value=v), "ctrl_rate") for v in vals]
        suc = [np.mean([r["success"] for r in group(rs, value=v)]) for v in vals]
        ax = axes[0, j]
        ax.errorbar(x, [m for m, _ in a], [s for _, s in a], color=C["mppi"], lw=2, marker="o",
                    ms=6, capsize=3, mec="white")
        for xi, (m, s), sv in zip(x, a, suc):
            ax.text(xi, m + s + 18, f"{sv:.0%}", ha="center", fontsize=7, color=INK2)
        ax.axhline(360, color=INK, lw=0.8, ls="--")
        ax.set_ylim(0, 680)
        ax.set_xlim(-0.45, len(vals) - 0.55)
        ax = axes[1, j]
        ax.errorbar(x, [m for m, _ in c], [s for _, s in c], color=C["mppi"], lw=2, marker="o",
                    ms=6, capsize=3, mec="white")
        ax.set_xticks(x)
        ax.set_xticklabels(vals)
        ax.set_xlabel(lab)
        axes[0, j].set_xticks(x)
        axes[0, j].set_xticklabels([])
        if "default" not in lab:
            d = {"E2_samples": "128", "E2_lambda": "0.1", "E2_sigma": "0.15", "E2_horizon": "0.4"}[tag]
            for ax_ in axes[:, j]:
                ax_.axvspan(vals.index(d) - 0.3, vals.index(d) + 0.3, color=GRID, alpha=0.6, lw=0, zorder=0)
    axes[0, 0].set_ylabel("clockwise angle in 20 s (deg)")
    axes[1, 0].set_ylabel("finger control rate (rad/s)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sweeps.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig: compute time
def fig_compute():
    rs = rows("E2_samples")
    vals = sorted(dict.fromkeys(r["value"] for r in rs), key=float)
    M = np.array([float(v) for v in vals])
    t = np.array([stat(group(rs, value=v), "plan_time")[0] for v in vals]) * 1000
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.plot(M, t, color=C["mppi"], lw=2, marker="o", ms=6, mec="white")
    for m, ti in zip(M, t):
        ax.annotate(f"{ti:.0f} ms", (m, ti), xytext=(-4, 7), textcoords="offset points", fontsize=7,
                    color=INK2, ha="right")
    ax.axhline(40, color=INK, lw=0.8, ls="--")
    ax.text(M[-1], 44, "real time (40 ms replan)", ha="right", fontsize=7, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(M)
    ax.set_xticklabels([str(int(m)) for m in M])
    ax.set_xlabel("samples M (horizon 0.4 s = 80 steps)")
    ax.set_ylabel("planning time per replan (ms)")
    fig.savefig(os.path.join(OUT, "fig_compute.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig: shapes
def fig_shapes():
    rs = rows("E3_shapes")
    shapes = list(dict.fromkeys(r["value"] for r in rs))
    nice = {"cyl_r25": "cylinder\nr=2.5 cm", "cyl_r30": "cylinder\nr=3.0 cm", "cyl_r35": "cylinder\nr=3.5 cm",
            "box_r25": "square prism\n5 cm", "hex_r28": "hex prism\n5.6 cm"}
    order = ["cyl_r25", "cyl_r30", "cyl_r35", "box_r25", "hex_r28"]
    shapes = [s for s in order if s in shapes]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    w = 0.36
    for k, p in enumerate(("mppi", "ps")):
        for i, s in enumerate(shapes):
            g = group(rs, planner=p, value=s)
            m, sd = stat(g, "cw_angle_deg")
            x = i + (k - 0.5) * (w + 0.03)
            ax.bar(x, m, w, color=C[p], label=NAME[p] if i == 0 else None, zorder=2)
            ax.errorbar(x, m, sd, color=INK, lw=1, capsize=2, zorder=3)
            ax.text(x, m + sd + 12, f"{np.mean([r['success'] for r in g]):.0%}", ha="center",
                    fontsize=7, color=INK2)
    ax.axhline(360, color=INK, lw=0.8, ls="--")
    ax.set_xticks(range(len(shapes)))
    ax.set_xticklabels([nice[s] for s in shapes], fontsize=8)
    ax.set_ylabel("clockwise angle in 20 s (deg)")
    ax.set_ylim(0, 680)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.savefig(os.path.join(OUT, "fig_shapes.png"))
    plt.close(fig)


# ---------------------------------------------------------------- Fig: ablation
def fig_ablation():
    rs = rows("E4_ablation")
    names = [("full", "full cost"), ("velocity_cost", "velocity\ntracking"), ("contact_3", "3-finger\ncontact"),
             ("weak_home", "weak posture\n(w_home=0.01)"), ("no_contact", "no contact\nterm")]
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for i, (v, lab) in enumerate(names):
        g = group(rs, value=v)
        m, sd = stat(g, "cw_angle_deg")
        ax.bar(i, m, 0.6, color=C["mppi"] if v == "full" else "#9dc8f7", zorder=2)
        ax.errorbar(i, m, sd, color=INK, lw=1, capsize=3, zorder=3)
        ax.text(i, m + sd + 12, f"{np.mean([r['success'] for r in g]):.0%}", ha="center", fontsize=7, color=INK2)
    ax.axhline(360, color=INK, lw=0.8, ls="--")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n for _, n in names], fontsize=8)
    ax.set_ylabel("clockwise angle in 20 s (deg)")
    ax.set_ylim(0, 620)
    fig.savefig(os.path.join(OUT, "fig_ablation.png"))
    plt.close(fig)


for f in (fig_e1, fig_tradeoff, fig_sweeps, fig_compute, fig_shapes, fig_ablation):
    f()
    print("ok", f.__name__)
