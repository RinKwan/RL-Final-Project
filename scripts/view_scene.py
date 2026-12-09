"""Open the scene in the interactive MuJoCo viewer.

  python scripts/view_scene.py --scene free            # uses results/grasp.json if present
  python scripts/view_scene.py --scene free --no-grasp # palm-down hand, fingers open, no grasp
  (macOS: run with mjpython instead of python)
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

from src.config import load_config  # noqa: E402
from src.env import Env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["hinge", "slide", "free"], default="free")
    ap.add_argument("--no-grasp", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(None, args.set)
    if args.no_grasp:
        cfg["grasp_file"] = os.path.join(ROOT, "results", "__none__.json")
    env = Env(cfg, args.scene, require_grasp=False)
    env.reset()
    i = env.info
    print(f"palm body: {i.palm_name}; fingers: {len(i.fingers)}; thumb = finger {i.thumb}")
    for a in range(env.model.nu):
        print(f"  actuator {a:2d} {env.model.actuator(a).name:>10s}  finger {i.act_finger[a]} rank {i.act_rank[a]}  "
              f"range [{i.ctrl_lo[a]:+.2f}, {i.ctrl_hi[a]:+.2f}]  abduction={bool(i.abduction[a])}")
    mujoco.viewer.launch(env.model, env.data)


if __name__ == "__main__":
    main()
