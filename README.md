# In-Hand Clockwise Rotation of a Cylinder with a Multi-Fingered Hand

Team: Yunfei Quan, Yulong Wang, Zixuan Xu

## Overview

This project controls a simulated robotic hand so that it rotates a cylinder, a stand-in for a plastic bottle, clockwise in the hand. The hand faces palm-down with the wrist fixed, and the cylinder is held only by the fingers. To keep the cylinder turning, the hand moves its fingers one at a time while the other fingers keep holding it. This is called finger gaiting.

The controller is **MPPI**, a sampling-based model predictive controller. At every control step it simulates many random variations of the finger motion over a short horizon and scores each one with a cost function. It then takes a weighted average that favors the better ones, applies the first part of the result, and repeats. MPPI needs no gradients, which suits contact-rich manipulation, where contacts start and stop suddenly.

**Goal:** the cylinder turns at least 360° clockwise within 20 seconds without being dropped.

| Level | Setting | Success criterion |
| --- | --- | --- |
| L0 | Cylinder starts grasped; the hand holds its initial posture | Held for 5 s without dropping |
| L1 | Cylinder mounted on a fixed vertical hinge | ≥ 360° clockwise in 20 s |

Clockwise is seen from above, with the world z-axis pointing up, so it corresponds to ω_z < 0. A drop means the cylinder centre falls 3 cm below its initial height, or its axis tilts more than 45°.

## Tools

- MuJoCo physics simulator, through its Python bindings.
- The Allegro Hand model.
- NumPy and Matplotlib.
