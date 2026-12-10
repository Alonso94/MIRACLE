"""Joint perception + Franka control: keyboard-drive the real EE while streaming
the camera and the perceived MIRACLE state from the same frames.

Each loop grabs one camera frame, extracts the MIRACLE state from it, commands
the EE to the keyboard target, and shows the frame (with --show). Goals are
detected once at start and frozen; objects + robot update every frame.

    arrows : move target (up/down -> +y/-y, right/left -> +x/-x)
    w / s  : z further from / closer to the arena
    r      : reset (home the arm)      q/esc : quit

    python scripts/real_world/test_perception_franka.py --source 0 --show
    python scripts/real_world/test_perception_franka.py --source 0 --mock
    python scripts/real_world/test_perception_franka.py --source zed --config robot.yaml
"""
import argparse
import time

import numpy as np
from pynput import keyboard

from miracle.real_world.perception import Perception
from miracle.real_world.control import FrankaInterface, Calib, _MockArm

STEP = 0.05
Z_STEP = 0.01


class KeyTarget:
    def __init__(self, z):
        self.x = self.y = 0.0
        self.z = z
        self.reset = False
        self.quit = False

    def on_press(self, key):
        if key == keyboard.Key.up:
            self.y = min(1.0, self.y + STEP)
        elif key == keyboard.Key.down:
            self.y = max(-1.0, self.y - STEP)
        elif key == keyboard.Key.right:
            self.x = min(1.0, self.x + STEP)
        elif key == keyboard.Key.left:
            self.x = max(-1.0, self.x - STEP)
        elif getattr(key, "char", None) == "w":
            self.z += Z_STEP
        elif getattr(key, "char", None) == "s":
            self.z -= Z_STEP
        elif key == keyboard.Key.esc or getattr(key, "char", None) == "q":
            self.quit = True
        elif getattr(key, "char", None) == "r":
            self.reset = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="USB index, 'zed', or 'realsense'")
    ap.add_argument("--mock", action="store_true", help="offline mock arm (default: real Franka)")
    ap.add_argument("--show", action="store_true", help="show the camera frames")
    ap.add_argument("--config", default=None,
                    help="path to robot.yaml (default: the packaged one); use this to "
                         "point at a rig-specific config, e.g. one with interface.kind: franky")
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source

    p = Perception(source=src)
    p.initialize()
    if args.mock:
        fi = FrankaInterface(cfg={}, arm=_MockArm(), calib=Calib(np.eye(2), np.array([0.4, 0.0]))).initialize()
    else:
        fi = FrankaInterface(cfg=args.config).initialize()

    kt = KeyTarget(fi.push_z)
    keyboard.Listener(on_press=kt.on_press).start()
    print("arrows=jog xy  w/s=z  r=reset  q/esc=quit")
    while not kt.quit:
        if kt.reset:
            fi.reset(robot_start=(0.0, 0.0))
            kt.x = kt.y = 0.0
            kt.z = fi.push_z
            kt.reset = False
        frame = p.grab()
        state, obs = p.observe(frame=frame)      # state from the SAME frame we show
        fi.goto_norm(kt.x, kt.y, z=kt.z)
        ex, ey = fi.read_ee_norm()
        if args.show:
            import cv2
            cv2.imshow("arena", frame)
            cv2.waitKey(1)
        line = " ".join(f"{n}=({e.xy[0]:+.2f},{e.xy[1]:+.2f})" for n, e in state.items())
        print(f"ee=({ex:+.2f},{ey:+.2f},z={kt.z:.3f})  obs{obs['observation'].shape}  {line}")
        time.sleep(0.05)
    print("quit.")


if __name__ == "__main__":
    main()
