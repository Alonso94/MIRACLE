import functools
import numpy as np

from miracle.tasks.base import BaseTask
from miracle.tasks.reward_calculator import RewardCalculator as R
import miracle.entities as en
import miracle.tasks.geom as geom

MIN_REGIONS = 2
MAX_REGIONS = 3
# we have really small goal regions in this domain so we can fit 3+ of them in
# the workspace
MIN_GOAL_SIZE = 0.4
MAX_GOAL_SIZE = 0.5
DEFAULT_ROBOT_POSE = ((0.368, 0.586), -0.854)
DEFAULT_BLOCK_COLOURS = [
    en.ShapeColour.GREEN,
    en.ShapeColour.GREEN,
    en.ShapeColour.BLUE,
]
DEFAULT_BLOCK_SHAPES = [
    en.ShapeType.PENTAGON,
    en.ShapeType.SQUARE,
    en.ShapeType.PENTAGON,
]
DEFAULT_BLOCK_POSES = [
    ((0.289, 0.030), -1.264),
    ((0.133, -0.561), 0.128),
    ((-0.336, 0.000), -3.1),
]
DEFAULT_REGION_XYHWS = [
    (-0.032, 0.348, 0.427, 0.468),
    (0.019, -0.391, 0.460, 0.458),
    (-0.681, 0.196, 0.498, 0.418),
]
DEFAULT_REGION_COLOURS = [
    en.ShapeColour.GREEN,
    en.ShapeColour.GREEN,
    en.ShapeColour.RED,
]


class FixColour(BaseTask):
    """There are several coloured regions, each containing a single block.
    Exactly one of the coloured regions has a block that _doesn't_ match its
    colour; the block should be removed from this region, but not the
    others."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def set_variant(self, args):
        self.real_reset_jitter = args.get('real_reset_jitter', False)
        self.rand_colours = args.get('rand_colours', False)
        self.rand_shapes = args.get('rand_shapes', False)
        self.rand_count = args.get('rand_count', False)
        self.rand_layout_minor = args.get('rand_layout_minor', False)
        self.rand_layout_full = args.get('rand_layout_full', False)
        if self.rand_count:
            assert self.rand_layout_full and self.rand_shapes \
                and self.rand_colours, "if shape count is randomised then " \
                "layout, shapes, and colours must be fully randomised too"

    def generate_entities(self):
        robot_pos, robot_angle = DEFAULT_ROBOT_POSE
        robot = self._make_robot(robot_pos, robot_angle)

        block_colours = DEFAULT_BLOCK_COLOURS
        region_colours = DEFAULT_REGION_COLOURS
        block_shapes = DEFAULT_BLOCK_SHAPES
        block_poses = DEFAULT_BLOCK_POSES
        region_xyhws = DEFAULT_REGION_XYHWS

        # randomise count
        n_regions = len(block_colours)
        if self.rand_count:
            n_regions = self.rng.randint(MIN_REGIONS, MAX_REGIONS + 1)
            block_poses = block_poses[:1] * n_regions
            region_xyhws = region_xyhws[:1] * n_regions

        # randomise colours
        if self.rand_colours:
            region_colours = self.rng.choice(en.SHAPE_COLOURS,
                                             size=n_regions).tolist()
            block_colours = list(region_colours)
            # randomly choose one block to be the odd one out
            odd_idx = self.rng.randint(len(block_colours))
            new_col_idx = self.rng.randint(len(en.SHAPE_COLOURS) - 1)
            if en.SHAPE_COLOURS[new_col_idx] == block_colours[odd_idx]:
                new_col_idx += 1
            block_colours[odd_idx] = en.SHAPE_COLOURS[new_col_idx]

        # randomise shapes
        if self.rand_shapes:
            block_shapes = self.rng.choice(en.SHAPE_TYPES,
                                           size=n_regions).tolist()

        # create all regions, randomising their height/width first if necessary
        if self.rand_layout_minor or self.rand_layout_full:
            if self.rand_layout_minor:
                hw_bound = self.JITTER_TARGET_BOUND
            else:
                hw_bound = None
            rand_hw = functools.partial(geom.randomise_hw,
                                        MIN_GOAL_SIZE,
                                        MAX_GOAL_SIZE,
                                        self.rng,
                                        linf_bound=hw_bound)
            region_xyhws = [(x, y, *rand_hw(current_hw=hw))
                            for x, y, *hw in region_xyhws]
        sensors = [
            en.GoalRegion(*xyhw, colour)
            for colour, xyhw in zip(region_colours, region_xyhws)
        ]
        self._sensors = sensors

        # set up blocks
        blocks = []
        for bshape, bcol, tcol, (bpos,
                                 bangle) in zip(block_shapes, block_colours,
                                                region_colours, block_poses):
            new_block = self._make_shape(shape_type=bshape,
                                         colour_name=bcol,
                                         init_pos=bpos,
                                         init_angle=bangle)
            blocks.append(new_block)

        self._block_ents = blocks

        if self.rand_layout_minor or self.rand_layout_full:
            sensors_robot = (*sensors, robot)
            if self.rand_layout_minor:
                pos_limits = self.JITTER_POS_BOUND
                rot_limit = self.JITTER_ROT_BOUND
            else:
                assert self.rand_layout_full
                pos_limits = rot_limit = None

            # randomise positions of goal regions and robot
            geom.randomise_all_poses(sensors_robot,
                                        rng=self.rng,
                                        rand_pos=True,
                                        rand_rot=True,
                                        rel_pos_linf_limits=pos_limits,
                                        rel_rot_limits=rot_limit)

            # shift blocks out of the way of each other
            sensor_poses = [s.init_pos for s in sensors]
            geom.shift_bodies(blocks, sensor_poses)
            # randomise each inner block position separately
            block_pos_limits = []
            for _,_, *sensor_hw in region_xyhws:
                block_pos_limit = max(0, min(sensor_hw) / 2 - self.SHAPE_RAD)
                if self.rand_layout_minor:
                    block_pos_limit = min(self.JITTER_POS_BOUND,
                                            block_pos_limit)
                block_pos_limits.append(block_pos_limit)
            geom.randomise_all_poses(blocks,
                                    rng=self.rng,
                                    rand_pos=True,
                                    rand_rot=True,
                                    rel_pos_linf_limits=block_pos_limits,
                                    rel_rot_limits=rot_limit)
        # RealResetJitter is NOT handled here: it is a cross-task regime applied
        # to the movable objects by BaseTask.apply_real_reset_jitter() after this
        # method returns, so every task supports it identically.

        self.num_of_sensor = len(sensors)
        self.num_of_blocks = len(blocks)
        entities = [*sensors, *blocks, robot]
        return entities

    def map_entities(self):
        self._robot = self._env._entities[-1]
        self._sensors = self._env._entities[:self.num_of_sensor]
        self._block_ents = self._env._entities[self.num_of_sensor:-1]

    def score_on_end_of_traj(self):
        # binary scoring: give score of 1 iff we get exactly the right result
        complete = True
        for sensor in self._sensors:
            overlap_ents = sensor.get_overlapping_ents(self._block_ents, fully_contained=False)
            for ent in overlap_ents:
                if ent.colour_name != sensor.colour_name:
                    complete = False
                    break
        return 1.0 if complete else 0.0

    def reward_potential(self):
        # Only dirty blocks should create progress. Averaging over clean
        # regions creates a high no-op reward because most regions start clean.
        robot_pos = R.robot_control_position(self, d=2)
        dirty_rewards = []
        nearest_dist = R.MAX_XY_DIST
        for sensor in self._sensors:
            overlap_ents = sensor.get_overlapping_ents(self._block_ents, fully_contained=False)
            for block in overlap_ents:
                if block.colour_name == sensor.colour_name:
                    continue
                block_pos = np.asarray(block.get_position())
                center = np.asarray(sensor.get_position())
                h = sensor.scale_size_to_normalized(sensor.h)
                w = sensor.scale_size_to_normalized(sensor.w)
                edge_dist = float(np.min(np.asarray([w / 2, h / 2]) - np.abs(block_pos - center)))
                half_min = max(min(w, h) / 2, 1e-6)
                dirty_rewards.append(R.clip01(1.0 - edge_dist / half_min))
                nearest_dist = min(nearest_dist, np.linalg.norm(robot_pos - block_pos))

        disturbed = 0
        tracked_correct = 0
        for block in self._block_ents:
            matching_sensors = [
                sensor for sensor in self._sensors
                if sensor.colour_name == block.colour_name
            ]
            if not matching_sensors:
                continue
            tracked_correct += 1
            if not any(sensor.get_overlapping_ents([block], fully_contained=False)
                       for sensor in matching_sensors):
                disturbed += 1
        disturbance_penalty = 0.0 if tracked_correct == 0 else disturbed / tracked_correct

        if not dirty_rewards:
            return R.clip01(1.0 - 0.5 * disturbance_penalty)

        dirty_reward = float(np.mean(dirty_rewards))
        robot_reward = R.distance_reward(nearest_dist)
        return R.clip01(
            (0.85 * dirty_reward + 0.15 * robot_reward)
            * (1.0 - 0.5 * disturbance_penalty)
        )
