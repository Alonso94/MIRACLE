import numpy as np

import miracle.entities as en


class RewardCalculator:
    MAX_XY_DIST = np.sqrt(8.0)
    PUSH_HEIGHT_TOL = 0.15

    REWARD_GAMMA = 0.99
    PROGRESS_SCALE = 5.0
    FIRST_SUCCESS_BONUS = 2.0
    SUSTAINED_SUCCESS_BONUS = 0.05
    STEP_COST = 0.005
    CLIP_REWARD = 10.0
    USE_CONTROL_ALIGNMENT_REWARD = True
    CONTROL_ALIGNMENT_SCALE = 0.5

    def __init__(self):
        self.prev_potential = 0.0
        self.was_successful = False

    @staticmethod
    def clip01(value):
        try:
            value = float(np.asarray(value))
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(value):
            return 0.0
        return float(np.clip(value, 0.0, 1.0))

    @classmethod
    def distance_reward(cls, distance, max_distance=None):
        if max_distance is None:
            max_distance = cls.MAX_XY_DIST
        return cls.clip01(1.0 - distance / max_distance)

    @staticmethod
    def robot_control_position(task, d=2):
        if task.robot_type in en.ARM_TYPES:
            return np.asarray(task._robot.get_position(d=max(d, 3))[:d])
        return np.asarray(task._robot.get_position(d=d))

    @staticmethod
    def point_to_region_distance(point, region):
        center = np.asarray(region.get_position(), dtype='float64')
        point = np.asarray(point, dtype='float64')
        h = region.scale_size_to_normalized(region.h)
        w = region.scale_size_to_normalized(region.w)
        delta = np.maximum(np.abs(point - center) - np.asarray([w / 2, h / 2]), 0)
        return np.linalg.norm(delta)

    @classmethod
    def object_control_alignment_reward(cls, robot_prev, robot_next,
                                        object_prev, object_next,
                                        target_pos, contact_radius,
                                        distance_scale):
        robot_prev = np.asarray(robot_prev, dtype='float64')[:2]
        robot_next = np.asarray(robot_next, dtype='float64')[:2]
        object_prev = np.asarray(object_prev, dtype='float64')[:2]
        object_next = np.asarray(object_next, dtype='float64')[:2]
        target_pos = np.asarray(target_pos, dtype='float64')[:2]

        if np.linalg.norm(robot_next - object_next) > contact_radius:
            return 0.0

        robot_delta = robot_next - robot_prev
        object_delta = object_next - object_prev
        goal_dir = target_pos - object_prev
        object_motion = np.linalg.norm(object_delta)
        if object_motion < 1e-8:
            return 0.0

        old_goal_dist = np.linalg.norm(object_prev - target_pos)
        new_goal_dist = np.linalg.norm(object_next - target_pos)
        object_goal_progress = max(old_goal_dist - new_goal_dist, 0.0)
        if object_goal_progress <= 0:
            return 0.0

        robot_norm = max(np.linalg.norm(robot_delta), 1e-8)
        goal_norm = max(np.linalg.norm(goal_dir), 1e-8)
        alignment_robot_object = max(
            float(np.dot(robot_delta, object_delta) / (robot_norm * object_motion)),
            0.0,
        )
        alignment_object_goal = max(
            float(np.dot(object_delta, goal_dir) / (object_motion * goal_norm)),
            0.0,
        )
        motion_scale = cls.clip01(object_motion / max(distance_scale, 1e-8))
        return float(
            object_goal_progress
            * alignment_robot_object
            * alignment_object_goal
            * motion_scale
        )

    def reset(self, task, eval_score):
        phi = self.current_potential(task)
        success = task.success_indicator(eval_score)
        self.prev_potential = phi
        self.was_successful = bool(success)
        return self.info(success, False, phi, phi, self.zero_diagnostics())

    def begin_step(self, task):
        if self.USE_CONTROL_ALIGNMENT_REWARD:
            return task.control_alignment_snapshot()
        return None

    def step(self, task, eval_score, control_prev=None):
        phi_prev = self.prev_potential
        phi_next = self.current_potential(task)
        success = task.success_indicator(eval_score)
        first_success = bool(success and not self.was_successful)
        reward_control_alignment = 0.0
        if self.USE_CONTROL_ALIGNMENT_REWARD:
            control_next = task.control_alignment_snapshot()
            reward_control_alignment = (
                self.CONTROL_ALIGNMENT_SCALE
                * task.control_alignment_reward(control_prev, control_next)
            )
        reward, diagnostics = self.compute(
            phi_prev,
            phi_next,
            success,
            first_success,
            reward_control_alignment,
        )
        self.prev_potential = phi_next
        self.was_successful = bool(success)
        return reward, self.info(
            success,
            first_success,
            phi_prev,
            phi_next,
            diagnostics,
        )

    def current_potential(self, task):
        return self.clip01(task.reward_potential())

    def compute(self, phi_prev, phi_next, success, first_success,
                reward_control_alignment):
        diagnostics = self.zero_diagnostics()
        diagnostics['reward_progress'] = self.PROGRESS_SCALE * (
            self.REWARD_GAMMA * phi_next - phi_prev
        )
        diagnostics['reward_success'] = (
            self.FIRST_SUCCESS_BONUS * float(first_success)
            + self.SUSTAINED_SUCCESS_BONUS * float(success)
        )
        diagnostics['reward_step_cost'] = -self.STEP_COST * (1.0 - float(success))
        diagnostics['reward_control_alignment'] = float(reward_control_alignment)
        reward_total = sum(diagnostics.values())

        reward_total = self.clip_total_reward(reward_total)
        diagnostics['reward_total'] = reward_total
        return reward_total, diagnostics

    def info(self, success, first_success, phi_prev, phi_next, diagnostics):
        info = {
            'success': float(success),
            'first_success': bool(first_success),
            'reward_type': 'dense',
            'reward_potential': phi_next,
            'reward_potential_prev': phi_prev,
        }
        info.update(diagnostics)
        return info

    def zero_diagnostics(self):
        return {
            'reward_progress': 0.0,
            'reward_success': 0.0,
            'reward_step_cost': 0.0,
            'reward_control_alignment': 0.0,
            'reward_total': 0.0,
        }

    def clip_total_reward(self, reward):
        if not np.isfinite(reward):
            reward = 0.0
        if self.CLIP_REWARD is not None:
            reward = np.clip(reward, -self.CLIP_REWARD, self.CLIP_REWARD)
        return float(reward)
