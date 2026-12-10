import math

import numpy as np

from miracle.tasks.base import BaseTask
from miracle.tasks.reward_calculator import RewardCalculator as R
import miracle.entities as en
import miracle.tasks.geom as geom


class MatchRegions(BaseTask):
    """Need to push blocks of a certain colour to the corresponding coloured
    region. Aim is for the robot to generalise _that_ rule instead of
    generalising others (e.g. "always move squares to this position" or
    something)."""
    def __init__(self,**kwargs):
        super().__init__(**kwargs)

    def set_variant(self, args):
        self.real_reset_jitter = args.get('real_reset_jitter', False)
        self.rand_target_colour = args.get('rand_target_colour', False)
        self.rand_shape_type = args.get('rand_shape_type', False)
        self.rand_shape_count = args.get('rand_shape_count', False)
        self.rand_layout_minor = args.get('rand_layout_minor', False)
        self.rand_layout_full = args.get('rand_layout_full', False)
        if self.rand_shape_count:
            assert self.rand_layout_full, \
                "if shape count is randomised then layout must also be " \
                "fully randomised"
            assert self.rand_shape_type, \
                "if shape count is randomised then shape type must also be " \
                "randomised"
            assert self.rand_target_colour, \
                "if shape count is randomised then shape colour must also " \
                "be randomised"

    def generate_entities(self):
        # make the robot
        robot_pos = np.asarray((-0.5, 0.1))
        robot_angle = 0.3 * math.pi
        # if necessary, robot pose is randomised below
        robot = self._make_robot(robot_pos, robot_angle)

        # set up target colour/region/pose
        if self.rand_target_colour:
            target_colour = self.rng.choice(en.SHAPE_COLOURS)
        else:
            target_colour = en.ShapeColour.GREEN
        distractor_colours = [
            c for c in en.SHAPE_COLOURS if c != target_colour
        ]
        target_h = 0.7
        target_w = 0.6
        target_x = 0.1
        target_y = 0.7
        if self.rand_layout_minor or self.rand_layout_full:
            if self.rand_layout_minor:
                hw_bound = self.JITTER_TARGET_BOUND
            else:
                hw_bound = None
            target_h, target_w = geom.randomise_hw(self.RAND_GOAL_MIN_SIZE,
                                                   self.RAND_GOAL_MAX_SIZE,
                                                   self.rng,
                                                   current_hw=(target_h,
                                                               target_w),
                                                   linf_bound=hw_bound)
        sensor = en.GoalRegion(target_x, target_y, target_h, target_w,
                               target_colour)
        # self.add_entities([sensor])
        self.__sensor_ref = sensor

        # set up spec for remaining blocks
        default_target_types = [
            en.ShapeType.STAR,
            en.ShapeType.SQUARE,
        ]
        default_distractor_types = [
            [],
            [en.ShapeType.PENTAGON],
            [en.ShapeType.CIRCLE, en.ShapeType.PENTAGON],
        ]
        default_target_poses = [
            # (x, y, theta)
            (0.8, -0.7, 0.8),
            (-0.68, 0.72, -0.29),
        ]
        default_distractor_poses = [
            # (x, y, theta)
            [],
            [(-0.05, -0.2, -2.66)],
            [(-0.75, -0.55, 1.2), (0.3, -0.82, -2.72)],
        ]

        if self.rand_shape_count:
            target_count = self.rng.randint(1, 2 + 1)
            distractor_counts = [
                self.rng.randint(0, 2 + 1) for c in distractor_colours
            ]
        else:
            target_count = len(default_target_types)
            distractor_counts = [len(lst) for lst in default_distractor_types]

        if self.rand_shape_type:
            shape_types_np = np.asarray(en.SHAPE_TYPES, dtype='object')
            target_types = [
                self.rng.choice(shape_types_np) for _ in range(target_count)
            ]
            distractor_types = [[
                self.rng.choice(shape_types_np) for _ in range(dist_count)
            ] for dist_count in distractor_counts]
        else:
            target_types = default_target_types
            distractor_types = default_distractor_types

        if self.rand_layout_full:
            # will do post-hoc randomisation at the end
            target_poses = [(0, 0, 0)] * target_count
            distractor_poses = [[(0, 0, 0)] * dcount
                                for dcount in distractor_counts]
        else:
            target_poses = default_target_poses
            distractor_poses = default_distractor_poses

        assert len(target_types) == target_count
        assert len(target_poses) == target_count
        assert len(distractor_types) == len(distractor_counts)
        assert len(distractor_types) == len(distractor_colours)
        assert len(distractor_types) == len(distractor_poses)
        assert all(
            len(types) == dcount
            for types, dcount in zip(distractor_types, distractor_counts))
        assert all(
            len(poses) == dcount
            for poses, dcount in zip(distractor_poses, distractor_counts))

        self.__target_shapes = [
            self._make_shape(shape_type=shape_type,
                             colour_name=target_colour,
                             init_pos=(shape_x, shape_y),
                             init_angle=shape_angle)
            for shape_type, (shape_x, shape_y,
                             shape_angle) in zip(target_types, target_poses)
        ]
        self.__distractor_shapes = []
        for dist_colour, dist_types, dist_poses \
                in zip(distractor_colours, distractor_types, distractor_poses):
            for shape_type, (shape_x, shape_y, shape_angle) \
                    in zip(dist_types, dist_poses):
                dist_shape = self._make_shape(shape_type=shape_type,
                                              colour_name=dist_colour,
                                              init_pos=(shape_x, shape_y),
                                              init_angle=shape_angle)
                self.__distractor_shapes.append(dist_shape)
        shape_ents = self.__target_shapes + self.__distractor_shapes
        self._shape_ents = shape_ents

        all_ents = (sensor, *shape_ents, robot)

        if self.rand_layout_minor or self.rand_layout_full:
            if self.rand_layout_minor:
                # limit amount by which position and rotation can be randomised
                pos_limits = self.JITTER_POS_BOUND
                rot_limits = self.JITTER_ROT_BOUND
            else:
                # no limits, can randomise as much as needed
                assert self.rand_layout_full
                pos_limits = 1
                rot_limits = np.pi
            # randomise rotations of all entities but goal region
            rand_rot = [False] + [True] * (len(all_ents) - 1)

            geom.randomise_all_poses(all_ents,
                                        rng=self.rng,
                                        rand_pos=True,
                                        rand_rot=rand_rot,
                                        rel_pos_linf_limits=pos_limits,
                                        rel_rot_limits=rot_limits)
        return all_ents

    def map_entities(self):
        self._robot = self._env._entities[-1]
        self.__sensor_ref = self._env._entities[0]
        self._shape_ents = self._env._entities[1:-1]

    def score_on_end_of_traj(self):
        overlap_ents = self.__sensor_ref.get_overlapping_ents(self._shape_ents, fully_contained=False)
        overlap_ents = set(overlap_ents)
        target_set = set(self.__target_shapes)
        distractor_set = set(self.__distractor_shapes)
        n_overlap_targets = len(target_set & overlap_ents)
        n_overlap_distractors = len(distractor_set & overlap_ents)
        # what fraction of targets are in the overlap set?
        target_frac_done = n_overlap_targets / len(target_set)
        if len(overlap_ents) == 0:
            contamination_rate = 0
        else:
            # what fraction of the overlap set are distractors?
            contamination_rate = n_overlap_distractors / len(overlap_ents)
        # score guide:
        # - 1 if all target shapes and no distractors are in the target region
        # - 0 if no target shapes in the target region
        # - somewhere in between if some are all target shapes are there, but
        #   there's also contamination (more contamination = worse, fewer
        #   target shapes in target region = worse).
        return target_frac_done * (1 - contamination_rate)

    def reward_potential(self):
        if self.success_indicator():
            return 1.0

        target_rewards = []
        for shape in self.__target_shapes:
            overlap_ents = self.__sensor_ref.get_overlapping_ents([shape], fully_contained=False)
            if len(overlap_ents) > 0:
                target_rewards.append(1.0)
            else:
                dist = R.point_to_region_distance(shape.get_position(), self.__sensor_ref)
                target_rewards.append(R.distance_reward(dist))
        if target_rewards:
            target_reward = 0.5 * float(np.mean(target_rewards)) + 0.5 * min(target_rewards)
        else:
            target_reward = 0.0

        overlap_ents = self.__sensor_ref.get_overlapping_ents(
            self._shape_ents,
            fully_contained=False,
        )
        distractor_set = set(self.__distractor_shapes)
        n_overlap_distractors = len(distractor_set & set(overlap_ents))
        contamination_rate = (
            0.0 if len(overlap_ents) == 0
            else n_overlap_distractors / len(overlap_ents)
        )

        unfinished_targets = [
            shape for shape, reward in zip(self.__target_shapes, target_rewards)
            if reward < 1.0
        ]
        if unfinished_targets:
            robot_pos = R.robot_control_position(self, d=2)
            robot_reward = max(
                R.distance_reward(np.linalg.norm(robot_pos - np.asarray(shape.get_position())))
                for shape in unfinished_targets
            )
        else:
            robot_reward = 1.0

        return R.clip01(
            (0.90 * target_reward + 0.10 * robot_reward)
            * (1.0 - contamination_rate)
        )
