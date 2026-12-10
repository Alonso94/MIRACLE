import gymnasium as gym

from .entities.robots import get_available_robots
from .tasks import get_available_tasks
from .miracle_gym import MiracleGym
from .tasks import ENV_CONFIGS

from .vec_env.miracle_env import MiracleEnv

Envs_variants= ['Demo', 'TestJitter', 'TestAll']
AVAILABLE_TASKS = get_available_tasks()
BENCHMARK_TASKS = AVAILABLE_TASKS[:6]
AVAILABLE_ROBOT_TYPES = get_available_robots()
BENCHMARK_ROBOTS = ['discrete', 'continuous', 'panda', 'tiago']

gym.register(
    id='Miracle-v0',
    entry_point=MiracleGym,
)

# Real-world arena (drives the physical tabletop reusing the same tasks). The
# OpenCV perception path is meant to be lazy so pure-sim use doesn't need cv2,
# but the camera backends (opencv/zed/realsense) are imported eagerly by
# real_world/perception -- guard so a missing optional dep (cv2, pyzed,
# pyrealsense2; see pyproject.toml's `realworld` extra) doesn't break
# plain `import miracle`. Real-world code paths still fail loudly, just at the
# point of use instead of at import time.
try:
    from .real_world import RealWorldMiracleEnv, DictPoseProvider, FrankaInterface
except ModuleNotFoundError as _real_world_import_error:
    import warnings as _warnings
    _warnings.warn(
        f"miracle.real_world unavailable ({_real_world_import_error}); "
        "install the 'realworld' extra to use real-hardware features.",
        stacklevel=2,
    )
    RealWorldMiracleEnv = DictPoseProvider = FrankaInterface = None