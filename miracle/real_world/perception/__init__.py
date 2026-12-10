"""Camera -> MIRACLE state for the real arena.

`Perception` (perception.py) turns a camera stream into MIRACLE observations,
recovering the image->arena calibration from the four corner tags every frame.
Cameras are pluggable `BaseCamera` drivers -- base_camera.py (contract +
`open_camera` factory) plus one module per backend (opencv/zed/realsense),
mirroring control's `BaseArm`. Everything is re-exported so callers keep using
`from miracle.real_world.perception import Perception, open_camera`.
"""
from .perception import (   # noqa: F401
    Perception,
    Entity,
    camera_ee_offset_mm,
    goal_reference_from_task,
    CONFIG_DIR,
    FIXED_Z,
    QPOS_DIM,
    _PlaneProj,
    _PoseProj,
    _solvepnp,
    _ray_to_plane,
    _homography,
    _project,
    _to_miracle,
    _detect,
    _detector,
)
from .base_camera import BaseCamera, open_camera   # noqa: F401
from .opencv_camera import OpenCVCamera            # noqa: F401
from .zed_camera import ZEDCamera                  # noqa: F401
from .realsense_camera import RealSenseCamera      # noqa: F401

__all__ = [
    "Perception", "Entity", "camera_ee_offset_mm", "goal_reference_from_task",
    "CONFIG_DIR", "BaseCamera", "open_camera",
    "OpenCVCamera", "ZEDCamera", "RealSenseCamera",
]
