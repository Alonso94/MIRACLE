import mujoco as mj
import math
import numpy as np
from miracle.utils.style import COLOURS_RGB, darken_rgb
from miracle.utils.semantic_embedding import SemanticEmbedding

from miracle.entities.base import Entity, canonicalize_robot_token
from scipy.spatial.transform import Rotation as R

class PointMassRobot(Entity):
    """A floating planar point-mass pusher driven by an ATTRACTOR controller.

    This is the sim proxy of the real-robot attractor regime
    (miracle/real_world/control/base_arm_control.py:act_attractor): a 2-D action
    is a normalized delta that moves a persistent position target, and a stiff
    MuJoCo position actuator chases that target (= the real velocity servo). The
    body has mass and condim=6 contact, so it pushes objects with real physics.
    """

    # Attractor law (mirrors robot.yaml interface.attractor), in NORMALIZED arena
    # coords like the real robot: target += STEP_SCALE*action, clamped to
    # +/-TGT_LIMIT. Matches real step_scale_norm=0.10 and safe_norm_limit=0.9.
    STEP_SCALE = 0.10
    TGT_LIMIT = 0.9
    # Matched to the physical pusher: the rig's tool is a cylindrical pin of 7.5 mm
    # diameter (real_world/configs/arena_55cm.yaml: pusher_pin_tip_diameter_mm), and
    # the arena's normalisation is half_size_mm = 275, so the pin radius is 3.75/275
    # normalised units. Contact occurs at pusher_radius + half_object, so the radius
    # sets where a trained policy stops relative to an object. RADIUS also feeds
    # get_size(), i.e. the robot's own size token in the observation.
    RADIUS = 3.75 / 275.0
    # Joint damping of the position actuator below. The real servo is a kinematic
    # velocity law v = clip(kp_per_s * (target - ee), max_speed_mps) with no
    # momentum, so the simulated body is heavily damped to track its target the
    # same way. The value is calibrated by replaying an identical open-loop action
    # sequence (axis/diagonal reversals and a ramp) in simulation and on the arm and
    # minimising the position discrepancy (scripts/check_sim_real_action_match.py in
    # the experiment repository).
    DAMPING = 100
    # Which real control_regime (robot.yaml interface.control_regime) set_action
    # mirrors: attractor (default, persistent target) | position | velocity. All
    # three drive the same position actuator/DAMPING physics above; only the
    # per-step actuator target computation differs.
    CONTROL_REGIME = "attractor"
    # position: mirrors base_arm_control.act() -- action is an absolute target,
    # moved toward at most this much per call from the current actual position.
    MAX_STEP_NORM = 0.15
    # velocity: mirrors base_arm_control.set_velocity() -- action is a velocity
    # direction (magnitude clamped to <= 1) applied from the current position, with
    # the same full-scale step as STEP_SCALE.
    VELOCITY_STEP_NORM = 0.10

    def __init__(self, radius, init_pos, init_angle, mass=1.0, height=0.05, camera_res=(64, 64)):
        """Initialize the robot.
        Args:
            radius (float): ignored; the pusher uses RADIUS (the physical pin).
            init_pos (tuple): the initial position of the robot (x, y).
            init_angle (float): the initial angle of the robot.
            mass (float): the mass of the robot.
            height (float): unused for the sphere; kept for signature compat.
            camera_res (tuple): the resolution of the camera.
        """
        self.robot_type = 'pointmass'
        self.embedding = SemanticEmbedding.get_robot_embed('realrobot')
        self.radius = self.RADIUS
        self.height = self.radius
        self.collision_radius = 1.5 * self.radius
        # rest the sphere on the ground plane: centre at z = radius
        self.init_pos = [*init_pos, self.radius]
        self.init_angle = [0, 0, 0]
        self.mass = mass
        self.camera_res = camera_res
        self.robot_color = darken_rgb(COLOURS_RGB['grey'])
        self.name = 'robot'
        self.action_type = 'continuous'
        self.joint_names = []
        self.angle = 0
        self.x = init_pos[0]
        self.y = init_pos[1]
        self._tgt = None          # persistent attractor target (slide-joint frame)
        # Stiff position actuators = the attractor servo. gear=1 so ctrl is the
        # target joint position directly; wide forcerange so it can push blocks.
        self.init_xml = f"""
        <mujoco>
            <compiler angle="radian" coordinate="local"/>
            <default>
                <geom condim="6"/>
                <joint damping="{self.DAMPING}"/>
                <position kp="500" ctrlrange="-3 3" ctrllimited="true"
                          forcerange="-150 150" forcelimited="true"/>
            </default>
            <actuator>
                <position name="joint_x" joint="joint_x"/>
                <position name="joint_y" joint="joint_y"/>
            </actuator>
        </mujoco>
        """

    def get_size(self):
        return self.scale_size_to_normalized(self.radius)

    def get_current_angle(self):
        """Get current angle from robot state."""
        rotation_matrix = self.state.xmat.reshape(3, 3)
        return math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])

    def setup(self, *args):
        super().setup(*args)
        self.old_angle = self.init_angle[2]
        """Create the robot specification."""
        spec = mj.MjSpec.from_string(self.init_xml)
        spec.compiler.degree = False
        spec.compiler.alignfree = True
        spec.add_material(name="plastic", specular=0.1, shininess=0.8)
        robot_body = spec.worldbody.add_body(name=self.name)
        # slide joints; damping (in the <default> above) stabilises the stiff
        # attractor servo against overshoot/hunting
        robot_body.add_joint(
            name="joint_x", type=mj.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0],
        )
        robot_body.add_joint(
            name="joint_y", type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0],
        )
        robot_body.add_geom(
            name="robot_geom",
            type=mj.mjtGeom.mjGEOM_SPHERE,
            size=[self.radius, 0, 0],
            rgba=[*self.robot_color, 1],
            mass=self.mass,
            friction=[1, 0.01, 0.01],
        )
        robot_body.add_site(name="pointmass")
        return robot_body

    def action_dim(self):
        """Get the action space of the robot."""
        return 2

    def sample_action(self):
        """Sample an action according to the robot specifications."""
        return np.random.uniform(-1, 1, self.action_dim())

    def go_to_home(self):
        # called on every env reset (base_env.reset) -- re-seed the attractor
        # target from the current pose on the next set_action.
        self._tgt = None
        return

    def set_action(self, action):
        """Drive the slide-joint position actuators to a per-step target computed
        per CONTROL_REGIME; the stiff servo (DAMPING above) chases it identically
        in all three regimes -- only the target computation differs."""
        a = np.clip(np.asarray(action, dtype=float).ravel()[:2], -1.0, 1.0)
        cur = np.asarray(self.get_position(d=2), float)
        if self.CONTROL_REGIME == "attractor":
            # mirrors act_attractor: integrate a persistent target.
            if self._tgt is None:
                self._tgt = cur   # seed from current pose
            self._tgt = np.clip(self._tgt + self.STEP_SCALE * a, -self.TGT_LIMIT, self.TGT_LIMIT)
        elif self.CONTROL_REGIME == "position":
            # mirrors act(): action is an ABSOLUTE target; move toward it from the
            # CURRENT actual position, capped to MAX_STEP_NORM. No persistent
            # memory -- recomputed fresh every call, unlike attractor.
            target = np.clip(a, -self.TGT_LIMIT, self.TGT_LIMIT)
            delta = target - cur
            dist = float(np.linalg.norm(delta))
            if dist > self.MAX_STEP_NORM:
                delta = delta * (self.MAX_STEP_NORM / dist)
            self._tgt = np.clip(cur + delta, -self.TGT_LIMIT, self.TGT_LIMIT)
        elif self.CONTROL_REGIME == "velocity":
            # mirrors set_velocity(): action is a velocity DIRECTION (magnitude
            # clamped to <=1), scaled by the per-step displacement budget and
            # applied from the current position.
            n = float(np.linalg.norm(a))
            v = a / n if n > 1.0 else a
            self._tgt = np.clip(cur + self.VELOCITY_STEP_NORM * v, -self.TGT_LIMIT, self.TGT_LIMIT)
        else:
            raise ValueError(f"unknown CONTROL_REGIME {self.CONTROL_REGIME!r}")
        # normalized target -> world -> joint qpos (displacement from init frame)
        world = self.to_arena_coords([float(self._tgt[0]), float(self._tgt[1]), 0.0])
        self.actuators[0].ctrl = float(world[0] - self.init_pos[0])
        self.actuators[1].ctrl = float(world[1] - self.init_pos[1])

    def get_qpos_qvel(self):
        """Masked contract: report ZERO proprioception, matching the real robot
        (which has none). Motion stays observable via the frame-stacked robot xy."""
        return np.zeros(2), np.zeros(2)

    def _get_raw_state(self):
        """Robot token, canonicalized for the sim<->real masked contract (only x,y
        informative; z/rotation/size fixed to match the real robot and demos)."""
        pos = self.get_position(d=3)
        radius = self.scale_size_to_normalized(self.radius)
        token = np.concatenate([pos, self.state.xmat, [radius, radius]])
        return {'robot': canonicalize_robot_token(token).round(3)}
