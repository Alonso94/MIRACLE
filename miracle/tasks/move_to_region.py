import numpy as np

from miracle.tasks.base import BaseTask
from miracle.tasks.reward_calculator import RewardCalculator as R
import miracle.entities as en
import miracle.tasks.geom as geom

SMALL_POS_BOUND = 0.05
DEFAULT_ROBOT_POSE = ((0.058, 0.53), 2.582)
DEFAULT_GOAL_COLOUR = en.ShapeColour.BLUE
DEFAULT_GOAL_XYHW = (-0.62, -0.17, 0.76, 0.75)


class MoveToRegion(BaseTask):
    """Simple task where the robot merely has to move to a single coloured goal
    region."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def set_variant(self, args):
        self.real_reset_jitter = args.get('real_reset_jitter', False)
        self.rand_poses_minor = args.get('rand_poses_minor', False)
        self.rand_poses_full = args.get('rand_poses_full', False)
        self.rand_goal_colour = args.get('rand_goal_colour', False)
        if self.rand_poses_minor:
            assert not self.rand_poses_full, \
                "cannot specify both 'rand_poses_minor' and 'rand_poses_full'"

    def generate_entities(self):
        goal_xyhw = DEFAULT_GOAL_XYHW
        if self.rand_poses_minor or self.rand_poses_full:
            # randomise width and height of goal region
            if self.rand_poses_minor:
                hw_bound = self.JITTER_TARGET_BOUND
            else:
                hw_bound = None
            sampled_hw = geom.randomise_hw(self.RAND_GOAL_MIN_SIZE,
                                            self.RAND_GOAL_MAX_SIZE,
                                            self.rng,
                                            current_hw=goal_xyhw[2:],
                                            linf_bound=hw_bound)
            goal_xyhw = (*goal_xyhw[:2], *sampled_hw)

        # colour the goal region
        if self.rand_goal_colour:
            goal_colour = self.rng.choice(
                np.asarray(en.SHAPE_COLOURS, dtype='object'))
        else:
            goal_colour = DEFAULT_GOAL_COLOUR

        # place the goal region
        assert len(goal_xyhw) == 4, goal_xyhw
        goal = en.GoalRegion(*goal_xyhw, goal_colour)

        self.__goal_ref = goal

        # now place the robot
        default_robot_pos, default_robot_angle = DEFAULT_ROBOT_POSE
        robot = self._make_robot(default_robot_pos, default_robot_angle)

        entities = [goal, robot]

        if self.rand_poses_minor or self.rand_poses_full:
            if self.rand_poses_minor:
                # limit amount by which position and rotation can be randomised
                pos_limits = self.JITTER_POS_BOUND
                rot_limits = [None, self.JITTER_ROT_BOUND]
            else:
                # no limits, can randomise as much as needed
                assert self.rand_poses_full
                pos_limits = rot_limits = None

            geom.randomise_all_poses(entities,
                                        # (self.__goal_ref, self._robot),
                                        self.rng,
                                        rand_pos=True,
                                        rand_rot=(False, True),
                                        rel_pos_linf_limits=pos_limits,
                                        rel_rot_limits=rot_limits)

        return entities

    def map_entities(self):
        self.__goal_ref = self._env._entities[0]
        self._robot = self._env._entities[1]

    def score_on_end_of_traj(self):
        # check if the robot overlap with the goal
        overlap_ents = self.__goal_ref.get_overlapping_ents([self._robot], fully_contained=True)
        if len(overlap_ents)>0:
            reward = 1.0
        else:
            reward = 0.0
        assert 0 <= reward <= 1
        return reward

    def reward_potential(self):
        # mirror score_on_end_of_traj: full credit only when fully contained.
        # Outside, use distance to the nearest valid point in the region rather
        # than distance to the center, since any contained point is valid.
        if self.score_on_end_of_traj() >= 1.0:
            return 1.0
        robot_pos = R.robot_control_position(self, d=2)
        dist = R.point_to_region_distance(robot_pos, self.__goal_ref)
        return R.distance_reward(dist)
