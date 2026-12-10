import numpy as np

from miracle.tasks.base import BaseTask
from miracle.tasks.reward_calculator import RewardCalculator as R
import miracle.entities as en
import miracle.tasks.geom as geom

DEFAULT_QUERY_COLOUR = en.ShapeColour.YELLOW
DEFAULT_QUERY_SHAPE = en.ShapeType.PENTAGON
DEFAULT_OUT_BLOCK_SHAPES = [
    en.ShapeType.PENTAGON,
    en.ShapeType.CIRCLE,
    en.ShapeType.CIRCLE,
    en.ShapeType.SQUARE,
    en.ShapeType.STAR,
    # last one is the target shape
    DEFAULT_QUERY_SHAPE,
]
DEFAULT_OUT_BLOCK_COLOURS = [
    en.ShapeColour.GREEN,
    en.ShapeColour.RED,
    en.ShapeColour.RED,
    en.ShapeColour.YELLOW,
    en.ShapeColour.BLUE,
    # last one is the target shape
    DEFAULT_QUERY_COLOUR,
]
DEFAULT_OUT_BLOCK_POSES = [
    ((-0.066751, 0.7552), 1.786),
    ((-0.05195, 0.31468), -0.028),
    ((0.57528, -0.46865), 2.341),
    ((0.40594, -0.74977), -1.325),
    ((0.45254, 0.3681), -2.655),
    # last one is the target shape
    ((0.76849, -0.10652), -1.47),
]
DEFAULT_ROBOT_POSE = ((-0.57, 0.25), 2.259)
DEFAULT_TARGET_REGION_XYHW = (-0.72, -0.22, 0.67, 0.72)
DEFAULT_QUERY_BLOCK_POSE = ((-0.33, -0.49), -2.081)


class FindDupe(BaseTask):
    """Task where robot has to find a block that is part of a group of
    duplicate blocks and bring it to the goal region. Every instance of this
    environment starts with one element of the duplicate group already inside a
    single goal region, and at least one element outside. Moving other
    duplicates into the goal region doesn't satisfy the goal.

    Details/corner cases: there's only ever one 'target' block in the goal
    region to start with. There will be at least one corresponding block with
    the *exact same attributes* outside of the goal region. There may be more
    than one corresponding block, and if that's the case then the robot only
    needs to fetch one of them (fetching more incurs no penalty)."""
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
        # make the robot (pose is randomised at end, if necessary)
        robot_pos, robot_angle = DEFAULT_ROBOT_POSE
        robot = self._make_robot(robot_pos, robot_angle)

        # sort out shapes and colours of blocks, including the target
        # shape/colour
        self.query_colour = DEFAULT_QUERY_COLOUR
        self.query_shape = DEFAULT_QUERY_SHAPE
        out_block_colours = DEFAULT_OUT_BLOCK_COLOURS
        out_block_shapes = DEFAULT_OUT_BLOCK_SHAPES
        n_out_blocks = len(DEFAULT_OUT_BLOCK_COLOURS)
        if self.rand_count:
            # have between 1 and 5 randomly generated blocks, plus one outside
            # block that always matches the query block
            n_out_blocks = self.rng.randint(1, 5 + 1) + 1
        n_distractors = n_out_blocks - 1

        if self.rand_colours:
            self.query_colour = self.rng.choice(en.SHAPE_COLOURS)
            out_block_colours = self.rng.choice(en.SHAPE_COLOURS,
                                                size=n_distractors).tolist()
            # last block always matches the query
            out_block_colours.append(self.query_colour)
        if self.rand_shapes:
            self.query_shape = self.rng.choice(en.SHAPE_TYPES)
            out_block_shapes = self.rng.choice(en.SHAPE_TYPES,
                                               size=n_distractors).tolist()
            out_block_shapes.append(self.query_shape)

        # create the target region
        target_region_xyhw = DEFAULT_TARGET_REGION_XYHW
        if self.rand_layout_minor or self.rand_layout_full:
            if self.rand_layout_minor:
                hw_bound = self.JITTER_TARGET_BOUND
            else:
                hw_bound = None
            target_hw = geom.randomise_hw(self.RAND_GOAL_MIN_SIZE,
                                          self.RAND_GOAL_MAX_SIZE,
                                          self.rng,
                                          current_hw=target_region_xyhw[2:],
                                          linf_bound=hw_bound)
            target_region_xyhw = (*target_region_xyhw[:2], *target_hw)
        sensor = en.GoalRegion(*target_region_xyhw, self.query_colour)
        self.__sensor_ref = sensor

        # set up poses, as necessary
        query_block_pose = DEFAULT_QUERY_BLOCK_POSE
        out_block_poses = DEFAULT_OUT_BLOCK_POSES
        if self.rand_count:
            # this will be filled out when randomising the layout
            out_block_poses = [((0, 0), 0)] * n_out_blocks

        # The "outside blocks" are those which need to be outside the goal
        # region in the initial state. That includes the clone of the query
        # block that we intentionally inserted above.
        outside_blocks = []
        # we also keep a list of blocks that count as target blocks
        for bshape, bcol, (bpos, bangle) in zip(out_block_shapes,
                                                out_block_colours,
                                                out_block_poses):
            new_block = self._make_shape(shape_type=bshape,
                                         colour_name=bcol,
                                         init_pos=bpos,
                                         init_angle=bangle)
            outside_blocks.append(new_block)


        # now add the query block
        assert len(query_block_pose) == 2
        query_block = self._make_shape(shape_type=self.query_shape,
                                       colour_name=self.query_colour,
                                       init_pos=query_block_pose[0],
                                       init_angle=query_block_pose[1])

        self._block_ents = [*outside_blocks, query_block]

        if self.rand_layout_minor or self.rand_layout_full:
            all_ents = (sensor, robot, *outside_blocks)
            if self.rand_layout_minor:
                # limit amount by which position and rotation can be randomised
                pos_limits = self.JITTER_POS_BOUND
                rot_limit = self.JITTER_ROT_BOUND
            else:
                # no limits, can randomise as much as needed
                assert self.rand_layout_full
                pos_limits = rot_limit = None

            geom.randomise_all_poses(all_ents,
                                        rng=self.rng,
                                        rand_pos=True,
                                        rand_rot=True,
                                        rel_pos_linf_limits=pos_limits,
                                        rel_rot_limits=rot_limit)

            # randomise the query block last, since it must be mostly inside
            # the (randomly-placed) sensor region
            query_pos_limit = max(
                0,
                min(target_region_xyhw[2:]) / 2 - self.SHAPE_RAD / 2)
            if self.rand_layout_minor:
                query_pos_limit = min(self.JITTER_POS_BOUND, query_pos_limit)
            geom.shift_bodies([query_block], [sensor.init_pos])
            geom.randomise_all_poses([query_block],
                                   rng=self.rng,
                                   rand_pos=True,
                                   rand_rot=True,
                                   rel_pos_linf_limits=[query_pos_limit],
                                   rel_rot_limits=rot_limit)

        entities = [sensor, *outside_blocks, query_block, robot]
        return entities

    def map_entities(self):
        self._robot = self._env._entities[-1]
        self.__sensor_ref = self._env._entities[0]
        self._block_ents = self._env._entities[1:-1]

    def score_on_end_of_traj(self):
        overlap_ents = self.__sensor_ref.get_overlapping_ents(self._block_ents, fully_contained=False)
        n_overlap_targets = 0
        for ent in overlap_ents:
            if ent.colour_name == self.query_colour.value and ent.shape_type == self.query_shape:
                n_overlap_targets += 1
        n_overlap_distractors = len(overlap_ents) - n_overlap_targets
        # what fraction of required targets are in the overlap set? (need 2;
        # more will not make difference)
        have_two_shapes = float(n_overlap_targets >= 2)
        if len(overlap_ents) == 0:
            contamination_rate = 0
        else:
            # what fraction of the overlap set are distractors?
            contamination_rate = n_overlap_distractors / len(overlap_ents)
        return have_two_shapes * (1 - contamination_rate)

    def reward_potential(self):
        if self.success_indicator():
            return 1.0

        # The final block is the query/reference block that starts in the goal.
        # It should be preserved, not counted as fetched-object progress.
        query_block = self._block_ents[-1]
        outside_blocks = self._block_ents[:-1]
        overlap_ents = self.__sensor_ref.get_overlapping_ents(
            self._block_ents, fully_contained=False,
        )
        overlap_set = set(overlap_ents)

        target_rewards = []
        target_blocks = []
        for block in outside_blocks:
            if (block.colour_name != self.query_colour.value
                    or block.shape_type != self.query_shape):
                continue
            target_blocks.append(block)
            if block in overlap_set:
                target_rewards.append(1.0)
            else:
                dist = R.point_to_region_distance(block.get_position(), self.__sensor_ref)
                target_rewards.append(R.distance_reward(dist))

        if not target_rewards:
            return self.score_on_end_of_traj()

        target_progress = max(target_rewards)
        n_overlap_targets = sum(
            ent.colour_name == self.query_colour.value
            and ent.shape_type == self.query_shape
            for ent in overlap_ents
        )
        n_overlap_distractors = len(overlap_ents) - n_overlap_targets
        contamination_rate = (
            0.0 if len(overlap_ents) == 0
            else n_overlap_distractors / len(overlap_ents)
        )
        query_preserved = 1.0 if query_block in overlap_set else R.distance_reward(
            R.point_to_region_distance(query_block.get_position(), self.__sensor_ref)
        )

        unfinished = [
            block for block, reward in zip(target_blocks, target_rewards)
            if reward < 1.0
        ]
        if unfinished:
            robot_pos = R.robot_control_position(self, d=2)
            robot_reward = max(
                R.distance_reward(np.linalg.norm(robot_pos - np.asarray(b.get_position())))
                for b in unfinished
            )
        else:
            robot_reward = 1.0

        return R.clip01(
            (0.85 * target_progress + 0.15 * robot_reward)
            * (1.0 - contamination_rate)
            * query_preserved
        )
