"""Tools for working with geometric primitives and randomising aspects of
geometry (shape, pose, etc.) for MuJoCo environments."""

import math
import numpy as np
from collections.abc import Iterable, Sequence
import mujoco as mj
import miracle.entities as en

def randomise_hw(min_hw, max_hw, rng, current_hw=None, linf_bound=None):
    if current_hw is None:
        current_hw = (min_hw + max_hw) / 2
    if linf_bound is None:
        linf_bound = (max_hw - min_hw) / 2
    new_hw = current_hw + rng.uniform(-linf_bound, linf_bound, size=2)
    new_hw = np.clip(new_hw, min_hw, max_hw)
    return new_hw

class PlacementError(Exception):
    """Raised when `pm_randomise_pose` cannot find an appropriate
    (non-colliding) pose for the given object."""

def detect_collisions(poses, collision_radiuses):
    """Check for collisions between objects with given poses and collision
    radiuses."""
    n = len(poses)
    for i in range(n):
        for j in range(i+1, n):
            distance = np.linalg.norm(np.array(poses[i]) - np.array(poses[j]))
            sum_radius = collision_radiuses[i] + collision_radiuses[j]
            if distance < sum_radius:
                return True
    return False


def randomise_all_poses(entities,
                        rng,
                        rand_pos=True,
                        rand_rot=True,
                        rel_pos_linf_limits=None,
                        rel_rot_limits=None,
                        max_retries=10):
    """Randomize poses of multiple bodies while avoiding collisions.
    
    Args:
        entities: List of entities to randomize
        rng: Random number generator
        rand_pos: Whether to randomize positions
        rand_rot: Whether to randomize rotations
        rel_pos_limits: Position change limits per body
        rel_rot_limits: Rotation change limits per body
        max_retries: Maximum placement attempts
    """
    nents = len(entities)
    rel_pos_limits = _listify(rel_pos_linf_limits, nents) 
    rel_rot_limits = _listify(rel_rot_limits, nents)
    rand_pos = _listify(rand_pos, nents)
    rand_rot = _listify(rand_rot, nents)
    xmin, xmax, ymin, ymax = [-1, 1, -1, 1]

    for retry in range(max_retries):
        try:
            poses = []
            collision_radiuses = []
            if rand_pos:
                for entity, rel_pos_limit in zip(entities, rel_pos_limits):
                    if isinstance(entity, en.RobotArm):
                        continue
                    current_pos = entity.init_pos
                    collision_radius = entity.collision_radius
                    if rel_pos_limit is not None:
                        new_pos = current_pos.copy()
                        new_pos[:2] = current_pos[:2] + rng.uniform(-rel_pos_limit, rel_pos_limit, 2)
                        new_pos[0] = float(np.clip(new_pos[0], xmin+collision_radius, xmax-collision_radius))
                        new_pos[1] = float(np.clip(new_pos[1], ymin+collision_radius, ymax-collision_radius))
                    else:
                        new_pos = [
                            rng.uniform(xmin+collision_radius, xmax-collision_radius),
                            rng.uniform(ymin+collision_radius, ymax-collision_radius),
                            current_pos[2]
                        ]
                    poses.append(new_pos)
                    collision_radiuses.append(collision_radius)

            # Check collisions
            if detect_collisions(poses, collision_radiuses):
                raise PlacementError
            
            # update entity positions
            for entity, new_pos in zip(entities, poses):
                if isinstance(entity, en.RobotArm):
                    continue
                entity.init_pos = new_pos
                
            if rand_rot:
                for entity, rel_rot_limit in zip(entities, rel_rot_limits):
                    if isinstance(entity, en.RobotArm) or isinstance(entity, en.GoalRegion):
                        continue
                    base = np.array(entity.init_angle, dtype=float)
                    current_angle = base[2]
                    if rel_rot_limit is not None:
                        # WRAP, don't clip: np.clip piled probability mass on +/-pi.
                        new_angle = current_angle + rng.uniform(-rel_rot_limit, rel_rot_limit)
                        new_angle = (new_angle + np.pi) % (2 * np.pi) - np.pi
                    else:
                        # caller's rng, not global np.random (which the caller cannot seed).
                        new_angle = rng.uniform(-np.pi, np.pi)
                    # rebind, don't mutate: init_angle aliases persistent storage, so an
                    # in-place write makes the jitter cumulative across resets.
                    base[2] = float(new_angle)
                    entity.init_angle = base
            break
                
                        
        except PlacementError: 
            continue


def _listify(value, n):
    """Convert single value to list of length n, or verify list length."""
    if isinstance(value, Iterable):
        if not isinstance(value, Sequence):
            rv = list(value)
        else:
            rv = value
        assert len(rv) == n
        return rv
    return [value] * n

def shift_bodies(bodies, poses, angles=None):
    """Move bodies to specified positions and angles.
    
    Args:
        bodies: List of entities to move
        poses: List of tuples ((x,y), angle) specifying target poses
        angles: List of angles specifying target angles
    """
    if not bodies:
        return
    for body, pos in zip(bodies, poses):
        # Update position while preserving z-coordinate
        body.init_pos[:2] = pos[:2]
    if not angles:
        return
    for body, angle in zip(bodies, angles):
        # Update z-axis rotation angle
        body.init_angle[2] = angle