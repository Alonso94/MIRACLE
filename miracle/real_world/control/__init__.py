"""Robot-arm control for the real MIRACLE arena.

`BaseArmInterface` (base_arm_control) is the driver-agnostic arena planar-pusher
controller; each robot is a thin subclass wiring a `BaseArm` driver:

  * `FrankaInterface` (franka_control) -- Franka, via franky (_FrankyArm), either
    in-process or hosted in the robot server (kind franky_server).

`RealWorldMiracleEnv(robot=...)` takes any `BaseArmInterface`. Everything is re-exported here
so callers can `from miracle.real_world.control import FrankaInterface, Calib`.
"""
from .base_arm_control import (
    BaseArm,
    BaseArmInterface,
    ResetStats,
    Calib,
    _MockArm,
    _fit_rigid_2d,
    _load_config,
    _tilt_deg,
    CONFIG_DIR,
    HALF_MM,
    TOOL_AXIS_LOCAL,
    TOP_DOWN_QUAT_XYZW,
)
from .franka_control import FrankaInterface, _FrankyArm
from .config_schema import validate_robot_config, ConfigError, SCHEMA_VERSION
from .preflight import (preflight_hardware_training, PreflightError,
                        PRODUCTION_REGIMES)
from .controller_state import ControllerState, StateMachine, IllegalTransition
from .faults import FaultCategory, ControlFault, classify

__all__ = [
    "BaseArm", "BaseArmInterface", "ResetStats", "Calib", "_MockArm", "_fit_rigid_2d",
    "_tilt_deg", "TOP_DOWN_QUAT_XYZW", "HALF_MM", "TOOL_AXIS_LOCAL", "CONFIG_DIR",
    "_load_config",
    "FrankaInterface", "_FrankyArm",
    "validate_robot_config", "ConfigError", "SCHEMA_VERSION",
    "preflight_hardware_training", "PreflightError", "PRODUCTION_REGIMES",
    "ControllerState", "StateMachine", "IllegalTransition",
    "FaultCategory", "ControlFault", "classify",
]
