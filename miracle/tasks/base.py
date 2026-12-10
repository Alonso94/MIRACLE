import abc
import math
import numpy as np

from miracle import entities as en
import miracle.tasks.geom as geom
from miracle.utils.phys_vars import PhysVar, PhysicsVariablesBase
from miracle.utils.semantic_embedding import SemanticEmbedding
from miracle.entities.base import canonicalize_robot_token

import os
import pickle

from scipy.spatial.transform import Rotation

# Robot types that are manipulator ARMS (have an oriented end-effector site).
# Used to gate the optional flange-down success criterion (see BaseTask).
ARM_ROBOT_TYPES = {'panda', 'fr3', 'xarm7', 'ur5e', 'ur10e', 'gen3',
                   'iiwa14', 'sawyer'}


class PhysicsVariables(PhysicsVariablesBase):
    """Default values & randomisation ranges for key physical parameters of the
    environment."""
    # robot_pos_joint_max_force = PhysVar(3, (2.5, 4))
    robot_pos_joint_max_force = PhysVar(3, (2.2, 3.5))
    robot_rot_joint_max_force = PhysVar(1, (0.7, 1.5))
    robot_finger_max_force = PhysVar(4, (2.5, 4.5))
    shape_trans_joint_max_force = PhysVar(1.5, (1.0, 1.8))
    shape_rot_joint_max_force = PhysVar(0.1, (0.07, 0.15))

class BaseTask(abc.ABC):
    ROBOT_RAD = 0.2
    ROBOT_MASS = 1.0
    SHAPE_RAD = ROBOT_RAD * 0.6
    HEIGHT = 0.1
    success_threshold = 0.95
    # ARENA_BOUNDS_LRBT = [-1, 1, -1, 1]
    # ARENA_SIZE_MAX = max(ARENA_BOUNDS_LRBT)
    # minimum and maximum size of goal regions used during randomisation
    RAND_GOAL_MIN_SIZE = 0.5
    RAND_GOAL_MAX_SIZE = 0.8
    RAND_GOAL_SIZE_RANGE = RAND_GOAL_MAX_SIZE - RAND_GOAL_MIN_SIZE
    # the following are used to standardise what "jitter" means across
    # different tasks
    # JITTER_PCT is the nominal strength; `jitter_pct` is a per-instance override (variant
    # key `jitter_scale`). The bounds are derived properties, so every task's existing
    # self.JITTER_*_BOUND call site scales automatically.
    JITTER_PCT = 0.5

    @property
    def jitter_pct(self):
        return getattr(self, '_jitter_pct', type(self).JITTER_PCT)

    @jitter_pct.setter
    def jitter_pct(self, value):
        self._jitter_pct = float(value)

    @property
    def JITTER_POS_BOUND(self):
        return self.jitter_pct / 2.0

    @property
    def JITTER_ROT_BOUND(self):
        return self.jitter_pct * np.pi

    @property
    def JITTER_TARGET_BOUND(self):
        return self.jitter_pct * self.RAND_GOAL_SIZE_RANGE / 2
    REAL_RESET_POS_BOUND = 8.0 / 275.0
    REAL_RESET_ROT_BOUND = np.pi
    real_reset_jitter = False
    # entity index -> (x, y, yaw), set per reset by MiracleGym from options['reset_poses'];
    # used to replay recorded initial states. None components keep the generated value.
    reset_poses = None

    """Base class for all tasks"""
    def __init__(self, rand_dynamics=False,
                    max_episode_steps=100,
                    require_ee_down=False,
                    ee_down_tol_deg=25.0,
                    ee_down_axis=(0.0, 0.0, 1.0),
                    ):
        self.max_episode_steps = max_episode_steps
        # Optional success criterion (arm robots only): the end-effector must
        # approach the region with its tool axis pointing DOWN (flange-down), not
        # in a tilted/weird wrist pose. OFF by default so existing tasks are
        # unchanged. ee_down_axis is the EE-LOCAL axis that should align with
        # world -Z; for the MIRACLE arm models (panda/fr3/...) the approach axis
        # is local +Z, verified against the panda EE site frame.
        self.require_ee_down = bool(require_ee_down)
        self.ee_down_tol_deg = float(ee_down_tol_deg)
        self.ee_down_axis = np.asarray(ee_down_axis, dtype=float)
        self._env = None
        self.name = self.__class__.__name__
        self.embedding = SemanticEmbedding.get_task_embed(self.name)
        self.seed()
        self.set_variant({})
        if rand_dynamics:
            # Randomise the physics properties of objects and the robot a
            # little bit.
            self._phys_vars = PhysicsVariables.sample(self.rng)
        else:
            self._phys_vars = PhysicsVariables.defaults()

    def register_env(self, env, robot_type):
        """Connect to environment"""
        self._env = env
        self.robot_type = robot_type

    def seed(self, seed=None):
        """Initialise the PRNG and return seed necessary to reproduce results."""
        if seed is None:
            seed = np.random.randint(0, (1 << 31) - 1)
        self.rng = np.random.RandomState(seed=seed)
        return [seed]

    def _make_robot(self, init_pos, init_angle):
        return en.Robot.create(robot_type=self.robot_type,
                 radius=self.ROBOT_RAD,
                 init_pos=init_pos,
                 init_angle=init_angle,
                 mass=self.ROBOT_MASS,
                 height = self.HEIGHT,
                 camera_res = self._env.res_hw,
                 )

    # Build-time block radius for the sim-to-real proxy only. None everywhere else, so
    # the published benchmark is untouched; the proxy sets it to the measured physical
    # radius so contact geometry matches the arena while `get_size()` -- and therefore
    # the observation and the recorded demonstrations -- keep SHAPE_RAD.
    TRANSFER_SHAPE_RAD = None

    def _make_shape(self, **kwargs):
        return en.Shape(shape_radius=self.SHAPE_RAD, height=self.HEIGHT,
                        transfer_radius=self.TRANSFER_SHAPE_RAD, **kwargs)

    def load_demos(self, add_semantics=True, rotation_representation='matrix',
                   canonicalize_robot=False):
        """Load demonstrations for this task, if available."""
        tasks_path = os.path.dirname(os.path.abspath(__file__))
        demos_file = f"{tasks_path}/demos/{self.name}_demos.pkl"

        if os.path.exists(demos_file):
            with open(demos_file, 'rb') as f:
                demo_trajs, acts = pickle.load(f)
                self.acts = acts
        elif hasattr(self, 'generate_data'):
            demo_trajs, acts = self.generate_data()
        else:
            print(f"Warning: Demo file not found at {demos_file}")
            # Return empty data or fallback
            return [], []
        self.demo_keys = list(demo_trajs[0][0].keys())
        self.demo_robot_key = [k for k in self.demo_keys if 'robot' in k][0]
        observations = [
            self.process_obs(
                trajs, add_semantics, rotation_representation,
                canonicalize_robot=canonicalize_robot,
            )
            for trajs in demo_trajs
            ]
        task_embed = np.array([self.embedding] * len(observations))
        return observations, task_embed

    def process_obs(self, obs, add_semantics, rotation_representation,
                    canonicalize_robot=False):
        # strip the keys from the values of all dict
        if add_semantics:
            obs = [[np.concatenate([np.array(v), SemanticEmbedding.get_embedding(k)]) for k, v in d_obs.items()] for d_obs in obs]
        else:
            # Preserve the [time, entity, feature] axes.
            obs = [[np.array(v) for v in d_obs.values()] for d_obs in obs]
        obs = np.array(obs)
        if canonicalize_robot:
            robot_index = self.demo_keys.index(self.demo_robot_key)
            obs[:, robot_index] = np.stack([
                canonicalize_robot_token(token)
                for token in obs[:, robot_index]
            ])
        # fix z axis coordinate to 0.05
        obs[..., 2] = 0.05
        if rotation_representation == 'quaternion':
            xyz, R, rest = obs[..., :3], obs[..., 3:12], obs[..., 12:]
            N,E,_ = R.shape
            R = R.reshape(N*E, 3, 3)
            Q = Rotation.from_matrix(R).as_quat(canonical=True, scalar_first=True)
            Q = Q.reshape(N, E, 4)
            obs = np.concatenate([xyz, Q, rest], axis=-1).round(3)
        return np.array(obs)

    def get_demo(self):
        """sample a demonstration to follow it"""
        if not hasattr(self, 'demos'):
            self.demos, _ = self.load_demos()
        sample_idx = np.random.randint(len(self.demos))
        traj = self.demos[sample_idx]
        acts = self.acts[sample_idx]
        robot_traj = traj[:,-1].tolist()
        return robot_traj, acts

    def set_variant(self, args):
        """Set up the task variant. This is called by the constructor, and
        should be overridden by subclasses to set up any task-specific
        parameters."""
        pass

    def apply_real_reset_jitter(self, entities):
        """Perturb movable objects the way the real arena's autoreset does."""
        objects = [ent for ent in entities if not isinstance(ent, en.GoalRegion)]
        if objects:
            # Rotation goes through randomise_all_poses with position, from the same seeded
            # rng. NOTE: still not collision-checked -- detect_collisions uses circular radii
            # (rotation-invariant) and runs before the rotation branch.
            geom.randomise_all_poses(objects,
                                     rng=self.rng,
                                     rand_pos=True,
                                     rand_rot=True,
                                     rel_pos_linf_limits=self.REAL_RESET_POS_BOUND,
                                     rel_rot_limits=self.REAL_RESET_ROT_BOUND)
        return entities

    def apply_reset_poses(self, entities):
        """Place entities at supplied initial poses: x, y in normalised arena
        coordinates (the observation convention) and yaw in radians about z. Indices
        follow the entity (and observation row) order of generate_entities()."""
        for index, (x, y, yaw) in self.reset_poses.items():
            entity = entities[int(index)]
            if x is not None:
                entity.init_pos = [float(x), float(y), *list(entity.init_pos)[2:]]
            if yaw is not None:
                angle = np.array(entity.init_angle, dtype=float)
                angle[2] = float(yaw)
                entity.init_angle = angle
        return entities

    def reward_potential(self):
        """State potential in [0, 1] for dense RL rewards.

        Tasks should override this with non-mutating, task-specific shaping.
        The fallback is only a safe potential based on the official score; the
        score itself remains the benchmark evaluation signal.
        """
        score = float(np.asarray(self.score_on_end_of_traj()))
        if not np.isfinite(score):
            return 0.0
        return float(np.clip(score, 0.0, 1.0))

    def dense_reward(self):
        """Compatibility alias for code that queries task-level dense reward."""
        return self.reward_potential()

    def ee_down_angle_deg(self):
        """Angle (deg) between the end-effector tool axis and straight down
        (world -Z). 0 = perfectly flange-down. Returns 0.0 when there is no
        oriented arm EE to measure (so non-arm tasks are never penalised)."""
        if getattr(self, 'robot_type', None) not in ARM_ROBOT_TYPES:
            return 0.0
        robot = getattr(self, '_robot', None)
        state = getattr(robot, 'state', None)
        if state is None or not hasattr(state, 'xmat'):
            return 0.0
        R = np.asarray(state.xmat, dtype=float).reshape(3, 3)
        world = R @ self.ee_down_axis
        n = float(np.linalg.norm(world))
        if n < 1e-9:
            return 0.0
        cos_ang = float(np.clip(np.dot(world / n, (0.0, 0.0, -1.0)), -1.0, 1.0))
        return math.degrees(math.acos(cos_ang))

    def ee_pointing_down(self):
        """True if the EE approach axis points within `ee_down_tol_deg` of down."""
        return self.ee_down_angle_deg() <= self.ee_down_tol_deg + 1e-9

    def success_indicator(self, eval_score=None):
        if eval_score is None:
            eval_score = self.score_on_end_of_traj()
        ok = float(eval_score >= self.success_threshold)
        # Optional flange-down gate: a reached region only counts as success if
        # the arm touched it with the tool pointing down (arm robots only).
        if ok and self.require_ee_down and not self.ee_pointing_down():
            return 0.0
        return ok

    def control_alignment_snapshot(self):
        return None

    def control_alignment_reward(self, prev_snapshot, next_snapshot):
        return 0.0

    @abc.abstractmethod
    def generate_entities(self):
        """Set up entities necessary for this environment, and reset any other
        data needed for the env. Must create a robot in addition to any
        necessary entities, and return bot hthe robot and the other entities
        separately.

        Returns: a tuple with the following elements:
            robot (en.Robot): an initialised robot to be controlled by the
                user.
            ents ([en.Entity]): list of other entities necessary for this
                environment."""

    @abc.abstractmethod
    def score_on_end_of_traj(self):
        """Compute the score for this trajectory. Only called at the last step
        of the trajectory.

        Returns:
           score (float): number in [0, 1] indicating the worst possible
               performance (0), the best possible performance (1) or something
               in between. Should apply to the WHOLE trajectory."""
