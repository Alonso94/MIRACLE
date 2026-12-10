import math
import warnings

import numpy as np

from miracle.tasks.base import BaseTask
from miracle.tasks.reward_calculator import RewardCalculator as R
import miracle.entities as en
import miracle.tasks.geom as geom


class MoveToCorner(BaseTask):
    def __init__(self, debug_reward=False, **kwargs):
        super().__init__(**kwargs)
        self.debug_reward = debug_reward
        if self.debug_reward:
            warnings.warn(
                "DEBUG REWARD ENABLED IN MOVE-TO-CORNER ENV! This reward is "
                "ONLY intended for training RL algorithms during debugging, "
                "so don't forget to disable it when benchmarking IL")

    def set_variant(self, args):
        self.real_reset_jitter = args.get('real_reset_jitter', False)
        self.rand_shape_colour = args.get('rand_shape_colour', False)
        self.rand_shape_type = args.get('rand_shape_type', False)
        self.rand_poses = args.get('rand_poses', False)

    def generate_entities(self):
        # make the robot
        robot_pos = np.asarray((0.4, -0.0))
        robot_angle = 0.05 * math.pi
        robot = self._make_robot(robot_pos, robot_angle)
        # self.add_entities([robot])

        shape_pos = np.asarray((0.1, -0.65))
        shape_angle = - 0.37 * math.pi
        shape_colour = en.ShapeColour.RED
        shape_type = en.ShapeType.SQUARE
        if self.rand_shape_colour:
            shape_colour = self.rng.choice(
                np.asarray(en.SHAPE_COLOURS, dtype='object'))
        if self.rand_shape_type:
            shape_type = self.rng.choice(
                np.asarray(en.SHAPE_TYPES, dtype='object'))

        shape = self._make_shape(shape_type=shape_type,
                                 colour_name=shape_colour,
                                 init_pos=shape_pos,
                                 init_angle=shape_angle)
        # self.add_entities([shape])
        self.__shape_ref = shape
        entities = [shape, robot]
        if self.rand_poses:
            geom.randomise_all_poses(
               entities,
                self.rng,
                rand_pos=True,
                rand_rot=True,
                rel_pos_linf_limits=self.JITTER_POS_BOUND,
                rel_rot_limits=self.JITTER_ROT_BOUND)

        return entities

    def map_entities(self):
        self._robot = self._env._entities[1]
        self.__shape_ref = self._env._entities[0]

    def load_demos(self, add_semantics=True, rotation_representation='matrix',
                    canonicalize_robot=False):
        obs, task_emb = super().load_demos(add_semantics, rotation_representation,
                                            canonicalize_robot=canonicalize_robot)
        obs = [o[:,::-1] for o in obs]  # reverse the order of the robot and shape
        return obs, task_emb


    def score_on_end_of_traj(self):
        shape_pos = np.asarray(self.__shape_ref.get_position())
        # target is top left
        dist = np.linalg.norm(np.asarray([-1.0, 1.0]) - shape_pos)
        succeed_dist = np.sqrt(2) / 4
        furthest_dist = np.sqrt(2)
        drange = (furthest_dist - succeed_dist)
        score = min(1.0, max(0.0, furthest_dist - dist) / drange)
        assert 0 <= score <= 1
        return score

    def reward_potential(self):
        if self.success_indicator():
            return 1.0

        shape_pos = np.asarray(self.__shape_ref.get_position())
        target_shape_pos = np.array((-1, 1))
        shape_to_corner_dist = np.linalg.norm(shape_pos - target_shape_pos)
        shape_reward = R.distance_reward(shape_to_corner_dist)

        # floor the robot-to-shape distance at the contact radius so the
        # auxiliary term saturates at touch instead of rewarding "hugging"
        robot_pos = R.robot_control_position(self, d=2)
        contact_dist = self.ROBOT_RAD + self.SHAPE_RAD
        robot_to_shape_raw = np.linalg.norm(robot_pos - shape_pos)
        robot_to_shape_dist = max(robot_to_shape_raw - contact_dist, 0.0)
        robot_reward = R.distance_reward(robot_to_shape_dist)

        if self.robot_type in en.ARM_TYPES:
            robot_pos_3d = R.robot_control_position(self, d=3)
            shape_z = float(self.__shape_ref.get_position(d=3)[2])
            z_reward = R.clip01(
                1.0 - abs(robot_pos_3d[2] - shape_z) / R.PUSH_HEIGHT_TOL
            )
            contact_pose_reward = R.clip01(
                0.7 * robot_reward + 0.3 * z_reward
            )
        else:
            contact_error = abs(robot_to_shape_raw - contact_dist)
            contact_pose_reward = R.distance_reward(contact_error)

        return R.clip01(
            0.70 * shape_reward
            + 0.20 * robot_reward
            + 0.10 * contact_pose_reward
        )

    def control_alignment_snapshot(self):
        return {
            'robot_pos': R.robot_control_position(self, d=2),
            'object_pos': np.asarray(self.__shape_ref.get_position()),
            'target_pos': np.array((-1, 1)),
            'contact_radius': self.ROBOT_RAD + self.SHAPE_RAD,
        }

    def control_alignment_reward(self, prev_snapshot, next_snapshot):
        if prev_snapshot is None or next_snapshot is None:
            return 0.0
        return R.object_control_alignment_reward(
            prev_snapshot['robot_pos'],
            next_snapshot['robot_pos'],
            prev_snapshot['object_pos'],
            next_snapshot['object_pos'],
            prev_snapshot['target_pos'],
            prev_snapshot['contact_radius'],
            R.MAX_XY_DIST,
        )

    def step(self, *args, **kwargs):
        obs, rew, terminated, truncated, info = super().step(*args, **kwargs)
        if self.debug_reward:
            # dense reward for training RL
            rew = self.debug_shaped_reward()
        return obs, rew, terminated, truncated, info

    def debug_shaped_reward(self):
        """Compute a heavily shaped reward. This should be sufficient to do RL
        on. It's quite helpful for tuning RL algorithms in new GAIL
        implementations."""
        return self.dense_reward()
