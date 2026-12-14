# In-Hand Clockwise Rotation of a Cylinder with a Multi-Fingered Hand

Course project for **ROB-GY 6323 Reinforcement Learning and Optimal Control for Autonomous Systems**.

Team: Yunfei Quan, Yulong Wang, Zixuan Xu

Final report: [`docs/Final_Report.pdf`](docs/Final_Report.pdf) · Slides: [`docs/Final_Presentation.pdf`](docs/Final_Presentation.pdf)

A simulated Allegro hand, palm facing down with the wrist fixed, holds a cylinder (a stand-in for a plastic bottle) with its fingers. It rotates the cylinder clockwise about its vertical axis by finger gaiting: one finger at a time is lifted and repositioned while the others keep holding. The controller is **MPPI (Model Predictive Path Integral control)**, a sampling-based MPC that uses MuJoCo itself as the model. We compare it with **Predictive Sampling**.

**Goal:** turn the cylinder at least 360° clockwise within 20 s without dropping it.

| Level | Setting | Success criterion |
| --- | --- | --- |
| L0 | Grasp only, no controller | Held for 5 s |
| L1 | Cylinder on a fixed vertical hinge | ≥ 360° in 20 s |
| L2 | Free cylinder (6 DoF) | ≥ 360° in 20 s, no drop in ≥ 7 of 10 trials |

Clockwise is seen from above, with world z pointing up, so ω_z < 0. A drop means the centre falls 3 cm below the grasp position, or the axis tilts more than 45°.

## Installation

```bash
git clone https://github.com/RinKwan/RL-Final-Project.git
cd RL-Final-Project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
python -m pytest tests -q        # checks the MuJoCo-free parts (11 tests)
```

This needs MuJoCo 3.x (3.3 or newer, below 4.0). The code builds the scene with `mujoco.MjSpec` and uses `mujoco.rollout`.

## Workflow

Run these steps in order. Each step has a pass criterion.

```bash
# 0. Look at the palm-down hand (fingers open, no grasp yet). macOS: use mjpython.
python scripts/view_scene.py --scene free --no-grasp

# 1. Find a stable palm-down grasp; writes results/grasp.json. Takes about 1 min.
python scripts/find_grasp.py

# 2. L0: hold the grasp for 5 s without a controller. Pass: no drop, drift < 1 cm.
python scripts/run_episode.py --scene free --planner none

# 3. L1: rotate on the hinge. Pass: >= 360 deg in 20 s.
python scripts/run_episode.py --scene hinge --planner mppi --video videos/l1_mppi.mp4

# 4. L2: free cylinder; start slow, then speed up.
python scripts/run_episode.py --scene free --planner mppi --set cost.omega_des=-0.3
python scripts/run_episode.py --scene free --planner mppi --video videos/l2_mppi.mp4

# 5. Experiments and figures
python scripts/run_exp.py --scene free --planners mppi ps --seeds 10 --tag compare
python scripts/run_exp.py --scene free --planners mppi --seeds 5 --sweep mppi.samples=32,64,128,256 --tag samples
python scripts/run_exp.py --scene free --planners mppi --seeds 5 --sweep mppi.lambda=0.01,0.1,1 --tag lambda
python scripts/run_exp.py --scene free --planners mppi --seeds 5 --sweep mppi.sigma=0.05,0.1,0.15,0.25 --tag sigma
python scripts/run_exp.py --scene free --planners mppi --seeds 5 --sweep mppi.horizon=0.2,0.4,0.6 --tag horizon
python scripts/plot_results.py results/compare      # angle_vs_time.png + markdown table
python scripts/plot_results.py results/samples      # sweep plot
```

All parameters live in `config.yaml`. Any of them can be overridden with `--set key=value`, for example `--set mppi.samples=256 hand.kp_scale=2`. On a headless machine, set `MUJOCO_GL=egl` to record videos.

## Reproducing the Final Results

The tuned settings are stored in two config files:

- `config_l1.yaml`: hinge, which reached 502° in 20 s.
- `config_l2.yaml`: free cylinder, palm down, with a stronger grip and finger-wise sampling.

```bash
python scripts/find_grasp.py                                    # L1 grasp -> results/grasp.json
python scripts/run_episode.py --scene hinge --config config_l1.yaml --video videos/l1_mppi.mp4
python scripts/run_all.py            # E1 methods, E2 sweeps, E3 shapes, E4 cost ablation (~2 h)
python scripts/run_all.py --only E1 E3   # or split the groups across machines
```

`run_all.py` writes `results/<group>/summary.csv`, `table.md` and figures, and it skips runs that are already finished.

| Group | Content |
| --- | --- |
| E1 | MPPI vs Predictive Sampling vs CEM, 10 seeds each |
| E2 | MPPI sweeps over samples M, temperature λ, noise σ, horizon H |
| E3 | Generalization across objects, with MPPI and PS: cylinders of radius 2.5/3/3.5 cm, a square prism, a hexagonal prism |
| E4 | Cost ablation: velocity instead of angle tracking, 3-finger contact, weak posture term, no contact term |

## Repository Structure

```
config.yaml               all parameters (simulation, cylinder, MPPI, cost weights, grasp search)
src/
  geometry.py             quaternion helpers, palm-down rotation, distance to the cylinder axis
  mppi_core.py            knot schedule, softmin weights, MPPI / Predictive Sampling update (no MuJoCo)
  cost.py                 running cost for a batch of rollouts (no MuJoCo)
  scene.py                builds the model with MjSpec: Menagerie Allegro, palm down, cylinder, sensors
  env.py                  reset to the grasp, readouts (omega_z, tilt, drop, finger contacts)
  planner.py              SamplingPlanner: mujoco.rollout + cost + MPPI/PS update, warm start
  episode.py              closed-loop episode, metrics, optional video
scripts/
  view_scene.py           interactive viewer and actuator listing
  find_grasp.py           automatic grasp search
  run_episode.py          one episode (L0 / L1 / L2)
  run_exp.py              planners (mppi / ps / cem) x seeds, parameter sweeps -> results/<tag>/summary.csv
  run_all.py              all final experiments E1-E4 + figures
  plot_results.py         figures and table for the report
tests/test_core.py        unit tests for geometry, MPPI update and cost
```

## Method

**Scene.** The Allegro hand (16 joints, position actuators) is loaded from Menagerie. `scene.py` does not assume how the Menagerie file orients the palm. It closes the fingers in forward kinematics, takes the direction the fingertips move as the palm normal, and rotates the hand so that this normal points to world −z, with the fingers along +x. Other scene settings:
- The cylinder is 3 cm in radius, 10 cm tall and weighs 40 g, with friction 1.5 and `condim` 4. It is attached by a hinge for L1 and a free joint for L2.
- Simulation: timestep 0.005 s, `implicitfast` integrator, elliptic friction cones, `impratio` 10.
- Sensors record the cylinder's position, quaternion and world-frame angular velocity, and the four fingertip positions. The rollout reads all task quantities from them.

**Grasp.** `find_grasp.py` searches over the finger closure, the thumb pose and the cylinder position around the fingertip centroid:
1. With gravity off, close the fingers onto the cylinder.
2. Turn gravity on and hold for 2 s.
3. Keep the best grasp that does not drop, drifts less than 1 cm, tilts less than 10°, and has the thumb plus at least two fingers in contact.

The control at that grasp becomes `u_home`.

**MPPI.** The control is the 16 joint targets. It is parameterized by K = 4 knots over a horizon H = 0.4 s and linearly interpolated between them. Every 0.04 s the planner:
1. Samples M = 128 perturbations ε_i ~ N(0, σ²I), with σ = 0.15 rad. ε_0 = 0, so the current plan stays a candidate.
2. Rolls out all candidates in parallel from the current state with `mujoco.rollout`.
3. Computes each rollout's cost S_i.
4. Weights the samples by w_i ∝ exp(−(S_i − S_min)/λ). The costs are normalized by S_max − S_min, so λ = 0.1 does not depend on the cost scale.
5. Updates the plan: Ū ← Ū + Σ w_i ε_i.
6. Executes the first 0.04 s.
7. Shifts Ū in time as a warm start.

**Predictive Sampling** uses the same sampler but keeps the best candidate, which is the λ → 0 limit of MPPI.

**Cost terms.** All weights are in `config.yaml`.

| Term | Purpose |
| --- | --- |
| w_rot (ω_z − ω_des)² | Rotate clockwise at the target speed (ω_des = −0.5 rad/s) |
| w_pos ‖Δp_xy‖² + w_pos_z Δp_z² | Keep the cylinder at the grasp position; z weighted more because the palm faces down |
| w_up (1 − cos tilt) | Keep the axis vertical |
| w_contact × (sum of the 3 smallest fingertip gaps) | At least 3 fingertips stay on the surface, which still lets one finger lift for gaiting |
| w_drop · 1{dropped} | Large penalty from the moment of a drop |
| w_home ‖u − u_home‖² + w_smooth ‖Δu‖² | Stay near the grasp posture; smooth commands |

## Tuning Guide

| Symptom | Try |
| --- | --- |
| `find_grasp.py` finds no valid grasp | `--set hand.kp_scale=3`, `cylinder.mass=0.03`, `cylinder.friction=[2.0,0.005,0.0001]` |
| Rotates the wrong way | The sign convention is ω_z < 0 for clockwise; check `cost.omega_des` is negative |
| Drops soon after rotation starts | Raise `cost.w_pos_z` and `cost.w_contact`, lower `mppi.sigma` to 0.08–0.1, lower `cost.omega_des` to −0.3 |
| Fingers jitter | Raise `cost.w_smooth` or `mppi.lambda`; use `mppi.knots=3` |
| Rocks back and forth, no net rotation | `mppi.horizon=0.6`; `mppi.samples=256` |
| Too slow | Lower `mppi.samples` or `mppi.horizon`; real time is not required |

## Results

All results are on the hinge (L1) with `config_l1.yaml`, unless noted. The full analysis is in [`docs/Final_Report.pdf`](docs/Final_Report.pdf).
Raw tables and figures are in `results/<group>/` (`summary.csv`, `table.md`, `*.png`).

| Planner | Success | Angle in 20 s | Time to 360° | Finger control rate | Plan time / 40 ms replan |
| --- | --- | --- | --- | --- | --- |
| MPPI (σ = 0.15) | 10/10 | 481 ± 37° | 14.5 ± 1.6 s | 2.80 rad/s | 73 ms |
| **MPPI, tuned (σ = 0.05)** | **10/10** | **539 ± 60° (median 560°)** | **13.5 ± 2.1 s** | **1.51 rad/s** | 74 ms |
| Predictive Sampling | 10/10 | 573 ± 4° | 12.4 ± 0.1 s | 15.62 rad/s | 78 ms |
| CEM | 8/10 | 482 ± 87° | 12.6 ± 0.1 s | 1.68 rad/s | 87 ms |

- **Cost design (E4):** tracking a moving target angle gives 473° in 20 s; velocity tracking with the same settings gives 38°.
- **Parameter sweeps (E2):**
  - The temperature λ trades accuracy against smoothness.
  - σ = 0.05 is both the most accurate and the smoothest setting.
  - Planning time is linear in the number of samples M: 20 ms at M = 32, 177 ms at M = 256. M ≤ 64 runs in real time.
- **Shapes (E3):** without re-tuning, MPPI succeeds on 4 of 5 objects: cylinders of r = 3 and 3.5 cm, a square prism and a hexagonal prism. It fails on the r = 2.5 cm cylinder. Predictive Sampling succeeds on all 5.
- **Free cylinder, palm down (L2):** not reached. In the grasp search, 0 of 972 palm-down fingertip grasps survived MPPI-like control noise. See the report for the analysis.

Videos: `videos/l1_mppi.mp4` (hinge, about 500° in 20 s) and `videos/l2_v3.mp4` (free cylinder: it holds about 10 s and then drops).

## References

1. H. Qi, A. Kumar, R. Calandra, Y. Ma, J. Malik. *In-Hand Object Rotation via Rapid Motor Adaptation.* CoRL 2022.
2. T. Howell, N. Gileadi, S. Tunyasuvunakool, K. Zakka, T. Erez, Y. Tassa. *Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo.* arXiv 2022.
3. G. Williams, A. Aldrich, E. Theodorou. *Model Predictive Path Integral Control: From Theory to Parallel Computation.* JGCD 2017.
4. MuJoCo and MuJoCo Menagerie, Google DeepMind.

## Real-time closed loop

The planner can now run in real time. `scripts/profile_plan.py` shows where planning time goes
(rollouts vs. cost) for several speed settings; `--realtime` makes the plant keep moving while the
planner computes, so slow planning shows up as delay instead of being hidden.

```bash
python scripts/profile_plan.py --config config_l1.yaml
python scripts/run_episode.py --scene hinge --config config_rt.yaml --realtime
python scripts/run_exp.py --scene hinge --config config_rt.yaml --planners mppi ps cem --seeds 10 --realtime --tag rt_compare
```
