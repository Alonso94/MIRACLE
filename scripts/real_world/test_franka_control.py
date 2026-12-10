"""Keyboard control of the real Franka end-effector over the arena.

Arrow keys jog the EE target in MIRACLE-normalized arena coords and w/s move it
along z (further from / closer to the arena surface); the target is commanded
every loop and the achieved EE pose is read back from FK. Targets past the config
workspace/surface limits are clipped, so the tip never drives into the board.

    arrows : move target (up/down -> +y/-y, right/left -> +x/-x)
    w / s  : z further from / closer to the arena
    r      : reset (home the arm)
    q/esc  : quit

    python scripts/real_world/test_franka_control.py           # real ROS2 Franka
    python scripts/real_world/test_franka_control.py --mock    # offline mock arm
    python scripts/real_world/test_franka_control.py --config robot.yaml  # custom robot.yaml
"""
import argparse
import time

import numpy as np
from pynput import keyboard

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


def build_robot(mock, config=None):
    if not mock:
        return FrankaInterface(cfg=config).initialize()  # robot.yaml (or --config) + real calibration
    fi = FrankaInterface(cfg={}, arm=_MockArm(), calib=Calib(np.eye(2), np.array([0.4, 0.0])))
    return fi.initialize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="offline mock arm (default: real Franka)")
    ap.add_argument("--config", default=None,
                    help="path to robot.yaml (default: the packaged one); use this to "
                         "point at a rig-specific config, e.g. one with interface.kind: franky")
    args = ap.parse_args()

    fi = build_robot(args.mock, args.config)
    kt = KeyTarget(fi.push_z)
    keyboard.Listener(on_press=kt.on_press).start()
    print("arrows=jog xy  w/s=z further/closer  r=reset  q/esc=quit")
    while not kt.quit:
        if kt.reset:
            fi.reset(robot_start=(0.0, 0.0))
            kt.x = kt.y = 0.0
            kt.z = fi.push_z
            kt.reset = False
        fi.goto_norm(kt.x, kt.y, z=kt.z)
        ex, ey = fi.read_ee_norm()
        print(f"target=({kt.x:+.2f},{kt.y:+.2f},z={kt.z:.3f}m) -> ee=({ex:+.2f},{ey:+.2f})")
        time.sleep(0.1)
    print("quit.")


if __name__ == "__main__":
    main()
