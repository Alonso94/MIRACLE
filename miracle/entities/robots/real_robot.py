import mujoco as mj
import math
import numpy as np
from miracle.utils.style import COLOURS_RGB, darken_rgb
from miracle.utils.semantic_embedding import SemanticEmbedding

from miracle.entities.base import Entity, canonicalize_robot_token


class RealRobot(Entity):
    """State-container proxy for the real Franka planar pusher (velocity control).

    This robot is NEVER stepped in physics -- on the real rig the Franka does the
    actual motion and MuJoCo is only a container for observations/scoring (see
    RealWorldMiracleEnv). So this class carries no dynamics: its pose is WRITTEN
    each frame from the arm's FK (env._write_robot -> set_entity_pose, which works
    because the body has a free joint), and it just needs the right action/
    observation shape.

    The action is a normalized 2-D Cartesian velocity ``[vx, vy] in [-1, 1]^2``
    (MIRACLE frame) -- the same contract the hardware honours via
    ``BaseArmInterface.set_velocity``. ``set_action`` is intentionally a no-op
    here: there is no sim body to drive; the env sends the velocity straight to
    the arm. Distinct from the 3-D ``continuous`` mobile robot (which advertises a
    gripper the arm has no counterpart for) and from ``PointMassRobot`` (bicycle
    dynamics)."""

    # Matched to the physical pusher, exactly as PointMassRobot.RADIUS is: the rig's
    # tool is a 7.5 mm-diameter pin (real_world/configs/arena_55cm.yaml:
    # pusher_pin_tip_diameter_mm) and the arena normalises by half_size_mm = 275.
    # The size is invisible to the policy (canonicalize_robot_token() overwrites the
    # token's size field) but not to the scorer: MoveToRegion's containment test uses
    # the robot radius as its margin, so proxy and rig must share this value.
    RADIUS = 3.75 / 275.0

    def __init__(self, radius, init_pos, init_angle, mass=0.1, height=0.05,
                 camera_res=(64, 64)):
        self.robot_type = 'realrobot'
        self.embedding = SemanticEmbedding.get_robot_embed(self.robot_type)
        # `radius` (BaseTask.ROBOT_RAD) is deliberately ignored in favour of the
        # measured pin radius, matching PointMassRobot's handling of the same
        # argument, so proxy and rig are scored against identical geometry.
        self.radius = self.RADIUS
        self.height = height
        self.collision_radius = 1.5 * self.radius
        self.init_pos = [*init_pos, 0.065]
        self.init_angle = [0, 0, init_angle]
        self.mass = mass
        self.camera_res = camera_res
        self.robot_color = darken_rgb(COLOURS_RGB['grey'])
        self.name = 'robot'
        self.action_type = 'continuous'
        self.joint_names = []
        # A free joint so the env's set_entity_pose can write the pusher's pose
        # straight from the arm FK (same mechanism the 'continuous' robot relies
        # on). No actuators: physics is never stepped for the real robot.
        self.init_xml = f"""
        <mujoco>
            <compiler angle="radian" coordinate="local"/>
            <default>
                <geom condim="6"/>
            </default>
        </mujoco>
        """

    def get_size(self):
        return self.scale_size_to_normalized(self.radius)

    def get_current_angle(self):
        rotation_matrix = self.state.xmat.reshape(3, 3)
        return math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])

    def setup(self, *args):
        super().setup(*args)
        """Create a simple free-jointed point-mass body (pose written externally)."""
        spec = mj.MjSpec.from_string(self.init_xml)
        spec.compiler.degree = False
        spec.compiler.alignfree = True
        spec.add_material(name="plastic", specular=0.1, shininess=0.8)
        robot_body = spec.worldbody.add_body(name=self.name)
        robot_body.add_freejoint(name="freejoint")
        robot_body.add_geom(
            name="robot_geom",
            material="plastic",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[self.radius, self.height, 0],
            rgba=[*self.robot_color, 1],
            mass=self.mass,
        )
        robot_body.add_site(name="realrobot")
        return robot_body

    def action_dim(self):
        return 2                              # [vx, vy] normalized velocity

    def sample_action(self):
        return np.random.uniform(-1.0, 1.0, self.action_dim())

    def go_to_home(self):
        return

    def set_action(self, action):
        """No-op: the real robot is not simulated. The env sends the velocity
        action to the arm via BaseArmInterface.set_velocity; this robot's pose is
        written from the arm FK, not integrated here."""
        return

    def get_qpos_qvel(self):
        """No sim joint state (physics not stepped). Return empties; the env pads
        qpos/qvel to a fixed width -- they are placeholders for the real robot."""
        return np.zeros(0), np.zeros(0)

    def _get_raw_state(self):
        """Robot observation row: (x, y, fixed z, flattened 3x3 rot, size, size) --
        the SAME layout as the mobile/continuous robot, so the observation matrix
        shape is unchanged when this robot type is used."""
        pos = self.get_position(d=2)
        radius = self.scale_size_to_normalized(self.radius)
        token = np.concatenate([pos, [0.05], self.state.xmat, [radius, radius]])
        # canonicalize for the sim<->real masked contract (matches pointmass + demos)
        return {'robot': canonicalize_robot_token(token).round(3)}
