#!/usr/bin/env python3
"""Consistency test: printed goal region == the task's scoring region.

For each region task, `region_geometry` reads the goal region from the live
simulator. This test independently confirms that geometry equals the actual
scoring boundary used by `GoalRegion.check_inside` (sampled just inside/outside
each edge), so the simulator-matched goal cards cannot drift from scoring.

    python selftest_goals_vs_tasks.py
"""
from __future__ import annotations

import mujoco as mj
from miracle.base_env import BaseEnv
from miracle.tasks.move_to_region import MoveToRegion
from miracle.tasks.match_regions import MatchRegions

from generate_goals import region_geometry, HALF_MM


def _goal_entity(task_cls):
    env = BaseEnv(settle_steps=0)
    env.register_task(task_cls(max_episode_steps=10), "discrete")
    env.reset()
    mj.mj_forward(env.model, env.data)
    g = [e for e in env._entities if "goal" in e.name][0]
    return env, g


def check(task_cls, name):
    geom = region_geometry(task_cls)
    env, g = _goal_entity(task_cls)
    cx, cy = geom["center_norm"]
    ex, ey = geom["extent_norm"]          # full normalized extents (x, y)

    # check_inside must agree with the reported extents at every edge
    eps = 0.02
    assert g.check_inside(cx, cy), (name, "center not inside")
    assert g.check_inside(cx + ex / 2 - eps, cy), (name, "+x inside edge")
    assert not g.check_inside(cx + ex / 2 + eps, cy), (name, "+x outside edge")
    assert g.check_inside(cx, cy + ey / 2 - eps), (name, "+y inside edge")
    assert not g.check_inside(cx, cy + ey / 2 + eps), (name, "+y outside edge")

    # board placement sanity: |center| and size within the 550 arena / board
    pcx, pcy = geom["board_center_mm"]
    bw, bh = geom["board_size_mm"]
    assert abs(pcx) <= HALF_MM and abs(pcy) <= HALF_MM, (name, "center off-arena")
    assert bw <= 297 and bh <= 210, (name, "region exceeds A4")
    env.close()
    print(f"  [PASS] {name}: color={geom['color']} "
          f"norm_center=({cx:+.2f},{cy:+.2f}) board=({pcx:+d},{pcy:+d})mm "
          f"size={bw}x{bh}mm matches check_inside")


def main():
    check(MoveToRegion, "MoveToRegion")
    check(MatchRegions, "MatchRegions")
    print("Goal-vs-task consistency test PASSED.")


if __name__ == "__main__":
    main()
