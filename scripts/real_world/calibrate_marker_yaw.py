#!/usr/bin/env python3
"""Measure per-object `marker_yaw_offset_deg` (glue-orientation rescue).

When an object's ArUco tag is glued at an unknown angle to the body, perception's
reported yaw is off by that constant -- always the case for the circle objects
(circular recess, any rotation looks fine). This one-off operator tool measures
the constant so the socket-drag reset and the observation's rotation feature use
the true body/socket axis:

  1. Place each object on the board with its RESET-SOCKET GROOVES aligned to the
     reference axis (the "arena +x" arrow on the 1:1 placement map).
  2. Run this with the EXTERNAL camera. It reports each detected object's RAW tag
     yaw = the `marker_yaw_offset_deg` to paste into configs/entities.yaml.

The value is mod 180 deg (the two sockets are symmetric, so the sign is free).

    python scripts/real_world/calibrate_marker_yaw.py --source zed
    python scripts/real_world/calibrate_marker_yaw.py --source realsense:834412070000
"""
from __future__ import annotations

import argparse
import math

import numpy as np

from miracle.real_world.perception import Perception


def _circular_mean_deg(vals):
    r = np.radians(vals)
    return math.degrees(math.atan2(float(np.mean(np.sin(r))), float(np.mean(np.cos(r)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="zed", help="external camera spec (idx/'zed'/'realsense[:serial]')")
    ap.add_argument("--samples", type=int, default=15, help="frames to average over")
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source

    p = Perception(source=src, interactive=False)
    for m in p._obj.values():                       # measure the RAW tag yaw
        m["marker_yaw_offset_deg"] = 0.0
    p.goals = []

    input("Place the objects with their socket grooves along arena +x, then press Enter...")
    acc = {}
    for _ in range(args.samples):
        state, _ = p.observe(frame=p.grab())
        for e in state.values():
            if e.meta.get("is_object"):
                acc.setdefault(e.name, []).append(math.degrees(e.yaw))

    if not acc:
        raise SystemExit("no objects detected -- check the camera sees the tags + corner tags")
    print("\n# paste per object into configs/entities.yaml (value is mod 180 deg):")
    for name in sorted(acc):
        deg = _circular_mean_deg(acc[name])
        deg = ((deg + 90.0) % 180.0) - 90.0         # fold to (-90, 90] (socket symmetry)
        print(f"  {name}: marker_yaw_offset_deg: {round(deg, 1)}   (n={len(acc[name])})")
    p.close()


if __name__ == "__main__":
    main()
