"""Real-world MIRACLE arena, importable from the installed `miracle` package.

Lets an external trainer drive the physical arena without a repo checkout:

    from miracle.real_world import RealWorldMiracleEnv, FrankaInterface
    from miracle.real_world.perception import Perception   # (pulls in cv2)

The clean path pairs a `Perception` (camera -> MIRACLE state) with a robot arm
interface (calibration + control); goals are fixed and only objects and the robot
are updated online. The env is arm-agnostic: `FrankaInterface` (Franka via franky)
subclasses the shared `base_arm_control.BaseArmInterface`. `DictPoseProvider` supplies explicit object poses for
tests/replay. The OpenCV perception path is loaded lazily (only when `Perception`
is constructed), so the env and arm interfaces import without cv2 installed.
"""
from .real_world_env import (
    RealWorldMiracleEnv,
    PoseProvider,
    DictPoseProvider,
)
from .control import FrankaInterface

__all__ = [
    "RealWorldMiracleEnv",
    "FrankaInterface",
    "PoseProvider",
    "DictPoseProvider",
]
