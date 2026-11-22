# In-Hand Clockwise Rotation of a Cylinder with a Multi-Fingered Hand

Course project for **ROB-GY 6323 Reinforcement Learning and Optimal Control for Autonomous Systems**.

Team: [Name 1], [Name 2], [Name 3]

## Overview

This project controls a simulated robotic hand so that it rotates a cylinder, a stand-in for a plastic bottle, clockwise in the hand. The hand faces palm-down with the wrist fixed, and the cylinder is held only by the fingers. To keep the cylinder turning, the hand moves its fingers one at a time while the other fingers keep holding it. This is called finger gaiting.

The controller is **MPPI (Model Predictive Path Integral control)**, a sampling-based model predictive controller. At every control step it simulates many random variations of the finger motion over a short horizon and scores each one with a cost function. It then takes a weighted average that favors the better ones, applies the first part of the result, and repeats. MPPI needs no gradients, which suits contact-rich manipulation, where contacts start and stop suddenly.

**Goal:** the cylinder turns at least 360° clockwise within 20 seconds without being dropped.

| Level | Setting | Success criterion |
| --- | --- | --- |
| L0 | Cylinder starts grasped; the hand holds its initial posture | Held for 5 s without dropping |
| L1 | Cylinder mounted on a fixed vertical hinge | ≥ 360° clockwise in 20 s |
| L2 | Free cylinder, 6 DoF, palm-down | ≥ 360° in 20 s, no drop in at least 7 of 10 trials |

Clockwise is seen from above, with the world z-axis pointing up, so it corresponds to ω_z < 0. A drop means the cylinder centre falls 3 cm below its initial height, or its axis tilts more than 45°.

## Tools

- [MuJoCo](https://mujoco.org/) 3.x physics simulator, through its Python bindings. We use `mujoco.rollout` for parallel rollouts.
- The Allegro Hand model (4 fingers, 16 joints, position actuators) from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
- NumPy and Matplotlib.
- Our MPPI implementation from HW4, extended for this task.

## Installation

```bash
git clone https://github.com/USERNAME/inhand-rotation-mppi.git
cd inhand-rotation-mppi

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # mujoco, numpy, matplotlib, pyyaml, imageio

# Hand model
git clone https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
```

## Repository Structure

```
inhand-rotation-mppi/
├── README.md
├── requirements.txt
├── config.yaml              # all parameters: MPPI settings, cost weights, scene options
├── scenes/
│   ├── scene_hinge.xml      # L1: palm-down Allegro + cylinder on a vertical hinge
│   └── scene_free.xml       # L2: palm-down Allegro + free cylinder
├── src/
│   ├── env.py               # load scene, reset to grasp keyframe, state readouts
│   ├── cost.py              # running cost for a batch of rollouts
│   ├── mppi.py              # MPPI planner
│   ├── predictive_sampling.py  # baseline: keep only the best sample
│   └── utils.py             # logging, angle unwrapping, video rendering
├── scripts/
│   ├── view_scene.py        # open a scene in the MuJoCo viewer
│   ├── run_episode.py       # run one controlled episode, optionally save a video
│   ├── run_exp.py           # batch experiments over seeds and parameters
│   └── plot_results.py      # figures for the report
├── results/                 # logs (.npz) and figures
└── videos/
```

## Usage

```bash
# Inspect the scene and the initial grasp
python scripts/view_scene.py --scene free

# Run MPPI on the hinge (L1) or free (L2) cylinder and save a video
python scripts/run_episode.py --scene hinge --planner mppi --video videos/l1_mppi.mp4
python scripts/run_episode.py --scene free  --planner mppi --video videos/l2_mppi.mp4

# Baseline
python scripts/run_episode.py --scene free --planner ps

# Batch experiments: 10 seeds per setting
python scripts/run_exp.py --scene free --planners mppi ps --seeds 10
python scripts/plot_results.py results/
```

## Method

**Problem.** At each replanning step the controller minimizes the sum of running costs ℓ(x_n, u_n) over a horizon of 0.4 s.

- The state x contains the hand's joint positions and velocities and the cylinder's pose and velocity.
- The control u is the 16 joint target angles.
- The dynamics are the MuJoCo simulation itself.

**Control parameterization.** The controls are defined at 4 knots over the horizon and linearly interpolated between them.

**MPPI step.** Each step works as follows:

1. Sample M perturbations ε_i ~ N(0, σ²I).
2. Simulate each plan Ū + ε_i in parallel from the current state.
3. Compute each rollout's total cost S_i.
4. Weight each sample by w_i ∝ exp(−(S_i − S_min)/λ).
5. Update the plan: Ū ← Ū + Σ w_i ε_i.
6. Execute the first 0.04 s.
7. Shift Ū in time as a warm start and replan.

**Cost terms.**

| Term | Purpose |
| --- | --- |
| (ω_z − ω_des)² | Rotate clockwise at the target speed; ω_z is in the world frame |
| ‖p − p_0‖², with z weighted more | Keep the cylinder in the hand and stop it from sliding down |
| 1 − cos(tilt) | Keep the cylinder upright |
| Σ max(0, d_k − r) | Keep the fingertips on the cylinder surface |
| 1{drop} | Large penalty for dropping |
| ‖u − u_home‖², ‖u_n − u_{n−1}‖² | Stay near the grasp posture; smooth motion |

**Starting parameters.** These are tuned during the project:

| Parameter | Value |
| --- | --- |
| Horizon | 0.4 s |
| Knots | 4 |
| Samples M | 128 |
| Noise σ | 0.15 rad |
| Temperature λ | 0.1, with costs normalized |
| Replan interval | 0.04 s |
| Timestep | 0.005 s |

**Baseline.** Predictive Sampling uses the same sampler but keeps only the single lowest-cost sample. This is the λ → 0 limit of MPPI.

### Implementation notes

- A free joint's angular velocity `qvel[3:6]` is in the body frame. Rotate it to the world frame before using ω_z.
- The yaw angle wraps at ±180°. Compute the accumulated rotation by integrating ω_z, or by `np.unwrap` on the yaw.
- The controller is not required to run in real time. Videos are rendered offline.

## Experiments

- **Comparison:** MPPI vs. Predictive Sampling.
- **Metrics:**
  - accumulated clockwise angle in 20 s
  - mean |ω_z − ω_des|
  - success rate over 10 seeds
  - time to drop
  - planning time per step
- **Ablations:**
  - number of samples M ∈ {32, 64, 128, 256}
  - temperature λ ∈ {0.01, 0.1, 1}
  - noise σ ∈ {0.05, 0.1, 0.15, 0.25}
  - horizon ∈ {0.2, 0.4, 0.6} s
- **Robustness (if time permits):** change the cylinder's mass, friction and diameter in the simulation, keeping the controller's settings fixed.

## Team and Timeline

| Member | Responsibility |
| --- | --- |
| [Name 1] | Simulation environment: scenes, grasp keyframe, state functions (`env.py`) |
| [Name 2] | Controller: MPPI and cost function (`mppi.py`, `cost.py`) |
| [Name 3] | Experiments: baseline, batch runs, plots, videos, report |

| Week | Milestone |
| --- | --- |
| 1 | Scene and stable palm-down grasp (L0); MPPI running on the hinge scene |
| 2 | L1 on the hinge; first rotation of the free cylinder |
| 3 | L2 success rate, experiments, video and final report |

## Status

- [x] Project scope and success criteria agreed with the instructor
- [x] Literature review
- [x] Repository and environment set up; Allegro model loaded
- [ ] Palm-down scene and stable grasp keyframe (L0)
- [ ] MPPI on the hinge cylinder (L1)
- [ ] MPPI on the free cylinder (L2)
- [ ] Baseline comparison and ablations
- [ ] Final report and video

## References

1. H. Qi, A. Kumar, R. Calandra, Y. Ma, J. Malik. *In-Hand Object Rotation via Rapid Motor Adaptation.* CoRL 2022.
2. T. Howell, N. Gileadi, S. Tunyasuvunakool, K. Zakka, T. Erez, Y. Tassa. *Predictive Sampling: Real-time Behaviour Synthesis with MuJoCo.* arXiv 2022.
3. G. Williams, A. Aldrich, E. Theodorou. *Model Predictive Path Integral Control: From Theory to Parallel Computation.* JGCD 2017.
4. MuJoCo and MuJoCo Menagerie, Google DeepMind.
