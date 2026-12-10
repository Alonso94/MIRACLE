import itertools as it

import numpy as np

from miracle.tasks.base import BaseTask
from miracle.tasks.reward_calculator import RewardCalculator as R
import miracle.entities as en
import miracle.tasks.geom as geom

INLIER_RAD_MULT = 1.5
MAX_SEP_RADS = 3.5
MIN_BLOCKS = 3
MAX_BLOCKS = 4
DEFAULT_ROBOT_POSE = ((0.702, -0.255), -1.222)
DEFAULT_BLOCK_COLOURS = [
    en.ShapeColour.BLUE,
    en.ShapeColour.YELLOW,
    en.ShapeColour.RED,
    en.ShapeColour.GREEN,
]
DEFAULT_BLOCK_SHAPES = [
    en.ShapeType.STAR,
    en.ShapeType.CIRCLE,
    en.ShapeType.STAR,
    en.ShapeType.PENTAGON,
]
DEFAULT_BLOCK_POSES = [((0.790, -0.820), -2.292), ((-0.177, 0.383), 2.979),
                       ((-0.051, -0.128), 1.124), ((-0.292, -0.745), -1.729)]


def longest_line(points, inlier_dist, max_separation):
    """Identifies lines of blocks by performing RANSAC-style robust regression,
    but with two differences:

    1. It exhaustively searches over all pairs, instead of randomly sampling.
    2. It ensures that the distance between adjacent pairs of blocks along the
       returned line is less than max_separation.

    Returns number of points in the longest identified line."""
    points = np.asarray(points)
    assert points.ndim == 2 and points.shape[1] == 2
    npts = len(points)
    best = min(1, npts)
    for i in range(npts - 1):
        for j in range(i + 1, npts):
            # draw a line (p_i -> p_j) and find all the inliers for that line
            pi = points[i]
            offs = points - pi[None]
            pj_off = offs[j]
            pj_unit = pj_off / np.linalg.norm(pj_off)
            proj_lens = np.squeeze(offs @ pj_unit[:, None], axis=1)
            assert len(proj_lens) == len(points)
            dists = np.linalg.norm(offs - proj_lens[:, None] * pj_unit, axis=1)
            inlier_inds, = np.nonzero(dists <= inlier_dist)
            if len(inlier_inds) <= best:
                continue
            # now that we've found the inliers, find the largest subsequence of
            # inliers that are separated by a distance of at most
            # max_separation along the line
            inlier_proj_lens = proj_lens[inlier_inds]
            inlier_proj_lens.sort()
            seps = np.abs(np.diff(inlier_proj_lens))
            # find longest run of nearby shapes
            all_runs = it.groupby(seps <= max_separation)
            one_run_lens = [len(list(r)) for v, r in all_runs if v]
            max_run = max(one_run_lens, default=0) + 1
            if max_run > best:
                best = max_run

    return best


class MakeLine(BaseTask):
    """In this environment, the objective is to put all blocks in a straight
    line, arranged at any angle."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.inlier_dist = self.SHAPE_RAD * INLIER_RAD_MULT
        self.max_sep = self.SHAPE_RAD * MAX_SEP_RADS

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

        block_shapes = DEFAULT_BLOCK_SHAPES
        block_colours = DEFAULT_BLOCK_COLOURS
        block_poses = DEFAULT_BLOCK_POSES
        if self.rand_count:
            n_blocks = self.rng.randint(MIN_BLOCKS, MAX_BLOCKS + 1)
            block_poses = block_poses[:1] * n_blocks
        else:
            n_blocks = len(block_shapes)
        if self.rand_colours:
            block_colours = self.rng.choice(en.SHAPE_COLOURS,
                                            size=n_blocks).tolist()
        if self.rand_shapes:
            block_shapes = self.rng.choice(en.SHAPE_TYPES,
                                           size=n_blocks).tolist()

        self._blocks = []
        for bshape, bcol, (bpos, bangle) in zip(block_shapes, block_colours,
                                                block_poses):
            new_block = self._make_shape(shape_type=bshape,
                                         colour_name=bcol,
                                         init_pos=bpos,
                                         init_angle=bangle)
            self._blocks.append(new_block)

        all_ents = (*self._blocks, robot)
        if self.rand_layout_minor or self.rand_layout_full:
            if self.rand_layout_minor:
                pos_limits = self.JITTER_POS_BOUND
                rot_limit = self.JITTER_ROT_BOUND
            else:
                assert self.rand_layout_full
                pos_limits = rot_limit = None

            geom.randomise_all_poses(all_ents,
                                        rng=self.rng,
                                        rand_pos=True,
                                        rand_rot=True,
                                        rel_pos_linf_limits=pos_limits,
                                        rel_rot_limits=rot_limit)
        return all_ents

    def map_entities(self):
        self._robot = self._env._entities[-1]
        self._blocks = self._env._entities[:-1]

    def score_on_end_of_traj(self):
        points = np.asarray([b.get_position() for b in self._blocks], dtype='float64')
        line_len = longest_line(points, self.inlier_dist, self.max_sep)
        max_line_len = len(points)
        # 2 outliers = score of 0; 1 outlier = score of 0.5; 0 outliers = score
        # of 1
        min_line_len = max(max_line_len - 2, 2)
        score = max(line_len - min_line_len, 0) / (max_line_len - min_line_len)
        return score

    def reward_potential(self):
        if self.success_indicator():
            return 1.0

        points = np.asarray([b.get_position() for b in self._blocks], dtype='float64')
        if len(points) < 2:
            return self.score_on_end_of_traj()

        centered = points - np.mean(points, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        line_unit = vt[0]
        proj_lens = centered @ line_unit
        perp_vecs = centered - proj_lens[:, None] * line_unit
        perp_dists = np.linalg.norm(perp_vecs, axis=1)
        line_fit_phi = R.clip01(
            1.0 - np.mean(perp_dists) / max(self.max_sep, 1e-6)
        )

        sorted_proj_lens = np.sort(proj_lens)
        gaps = np.diff(sorted_proj_lens)
        extent = float(sorted_proj_lens[-1] - sorted_proj_lens[0])
        min_extent = max(2.0 * self.SHAPE_RAD * (len(points) - 1), 1e-6)
        extent_phi = R.clip01(extent / min_extent)
        line_fit_phi *= extent_phi
        if len(gaps) > 0:
            mean_gap = max(float(np.mean(gaps)), 1e-6)
            spacing_cv = float(np.std(gaps) / mean_gap)
            even_spacing_phi = R.clip01(1.0 - spacing_cv)
            max_gap = float(np.max(gaps))
            gap_limit_phi = R.clip01(
                1.0 - max(0.0, max_gap - self.max_sep) / max(self.max_sep, 1e-6)
            )
            spacing_phi = 0.5 * even_spacing_phi + 0.5 * gap_limit_phi
        else:
            spacing_phi = 1.0
        spacing_phi *= extent_phi
        worst_block_idx = int(np.argmax(perp_dists))

        robot_pos = R.robot_control_position(self, d=2)
        worst_block_pos = np.asarray(self._blocks[worst_block_idx].get_position())
        robot_reward = R.distance_reward(np.linalg.norm(robot_pos - worst_block_pos))
        return max(
            self.score_on_end_of_traj(),
            R.clip01(
                0.45 * line_fit_phi
                + 0.30 * extent_phi
                + 0.20 * spacing_phi
                + 0.05 * robot_reward
            ),
        )
