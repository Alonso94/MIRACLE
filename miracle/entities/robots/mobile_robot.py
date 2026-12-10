import mujoco as mj
import math
import numpy as np
from miracle.utils.style import COLOURS_RGB, darken_rgb
from miracle.utils.semantic_embedding import SemanticEmbedding
from .utils import ACTION_NUMS_FLAGS_NAMES, ACTION_ID_TO_FLAGS, RobotAction

from miracle.entities.base import Entity
from scipy.spatial.transform import Rotation as R

def softmax(logits, axis=-1):
    """Compute softmax values for each set of scores in logits."""
    exp_logits = np.exp(logits - np.max(logits, axis=axis, keepdims=True))
    return exp_logits / np.sum(exp_logits, axis=axis, keepdims=True)

class MobileRobot(Entity):
    """A class to create a robot in the environment."""
    def __init__(self, radius, init_pos, init_angle, mass=1.0, height=0.05, 
                 robot_type = 'discrete' , camera_res = (64, 64)):
        """Initialize the robot.
        Args:
            radius (float): the radius of the robot.
            init_pos (tuple): the initial position of the robot (x, y, z).
            init_angle (float): the initial angle of the robot.
            mass (float): the mass of the robot.
            height (float): the height of the robot.
            robot_type (str): the type of the robot.
            camera_res (tuple): the resolution of the camera.
        """
        self.robot_type = robot_type
        self.embedding = SemanticEmbedding.get_robot_embed(robot_type)
        self.action_type = 'continuous' if robot_type != 'discrete' else 'discrete'
        self.radius = radius
        self.collision_radius = 1.5 * radius
        self.init_pos = [*init_pos, 0.065]
        self.init_angle = [0,0,init_angle]
        self.height = height
        self.mass = mass
        self.camera_res = camera_res
        # max angle from vertical on inner side and outer
        self.finger_rot_limit_outer = math.pi / 16
        self.finger_rot_limit_inner = 0
        self.robot_color = COLOURS_RGB['grey']
        self.robot_color = darken_rgb(self.robot_color)
        self.name = 'robot'
        self.joint_names = []
        self.init_xml_diff=f"""
        <mujoco>
            <compiler angle="radian" coordinate="local"/>
            <default>
                <joint armature="1" damping="5"/>
                <geom contype="1" conaffinity="1" condim="3" 
                    friction="2 0.5 0.5" 
                    solref="0.01 1" 
                    solimp="0.95 0.99 0.001"
                    margin="0.002"/>
            </default>
            <tendon>
                <!-- Finger tendons -->
                <fixed name="gripper_tendon">
                    <joint joint="finger_joint_left" coef="1"/>
                    <joint joint="finger_joint_right" coef="-1"/>
                </fixed>
            </tendon>

            <actuator>
                <!-- wheels actuators -->
                <velocity name="motor_wheel_left" joint="joint_wheel_left" kv="50" gear="1" ctrlrange="-10 10"/>
                <velocity name="motor_wheel_right" joint="joint_wheel_right" kv="50" gear="1" ctrlrange="-10 10"/>
                <!-- Gripper actuator -->
                <position name="gripper" tendon="gripper_tendon" kp="100" gear="1" ctrlrange="0 10"/>
            </actuator>
        </mujoco>
        """
        self.init_xml_discrete=f"""
        <mujoco>
            <compiler angle="radian" coordinate="local"/>
            <default>
                <joint armature="1" damping="5"/>
                <geom contype="1" conaffinity="1" condim="3" 
                    friction="2 0.5 0.5" 
                    solref="0.01 1" 
                    solimp="0.95 0.99 0.001"
                    margin="0.002"/>
            </default>
            <tendon>
                <!-- Finger tendon -->
                <fixed name="gripper_tendon">
                    <joint joint="finger_joint_left" coef="1"/>
                    <joint joint="finger_joint_right" coef="-1"/>
                </fixed>
            </tendon>

            <actuator>
                <velocity name="joint_x" joint="x_joint" kv="50000" gear="1"/>
                <velocity name="joint_y" joint="y_joint" kv="50000" gear="1"/>
                <velocity name="joint_th" joint="th_joint" kv="1000" gear="1"/>
                <!-- Gripper actuator -->
                <position name="gripper" tendon="gripper_tendon" kp="100" gear="1" ctrlrange="0 10"/>
            </actuator>
        </mujoco>
        """

    def get_size(self):
        return self.scale_size_to_normalized(self.radius)

    def setup(self, *args):
        super().setup(*args)
        """Create the robot specification."""
        if self.robot_type == 'continuous':
            self.init_xml = self.init_xml_diff
        else:
            self.init_xml = self.init_xml_discrete
        spec = mj.MjSpec.from_string(self.init_xml)
        spec.compiler.degree = False
        spec.compiler.alignfree = True
        # add plastic materia
        spec.add_material(
            name="plastic",
            specular = 0.1,
            shininess=0.8
        )
        # Create robot directly in worldbody
        robot_body = spec.worldbody.add_body(name=self.name)
        if self.robot_type == 'discrete':
            y_axis = [-math.cos(self.init_angle[2]), math.sin(self.init_angle[2]), 0]
            x_axis = [math.sin(self.init_angle[2]), math.cos(self.init_angle[2]), 0]
            robot_body.add_joint(name='x_joint', type=mj.mjtJoint.mjJNT_SLIDE, axis=x_axis)
            robot_body.add_joint(name='y_joint', type=mj.mjtJoint.mjJNT_SLIDE, axis=y_axis)
            # robot_body.add_joint(name='x_joint', type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 1, 0])
            # robot_body.add_joint(name='y_joint', type=mj.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0])
            robot_body.add_joint(name='th_joint', type=mj.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1])
        else:
            robot_body.add_freejoint(name="freejoint")
        # Main body geometry
        robot_body.add_geom(
            name="main_body",
            material="plastic",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[self.radius, self.height, 0],
            rgba=[*self.robot_color, 1],
            mass=self.mass,
        )
        # Add eyes (visual only)
        eyes_body = robot_body.add_body(name="eyes")
        eye_radius = 0.2 * self.radius
        side_map = {1: 'right', -1: 'left'}
        for side in [-1, 1]:
            eye_pos = [side * 0.4 * self.radius, 0.3 * self.radius, self.height * 1.01]
            # White part
            eyes_body.add_geom(
                name=f"eye_{side_map[side]}_white",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                pos=eye_pos,
                size=[eye_radius, 0, 0],
                rgba=[1, 1, 1, 1],
                mass = self.mass/10
            )
            # Pupil (black part)
            eyes_body.add_geom(
                name=f"eye_{side_map[side]}_pupil",
                type=mj.mjtGeom.mjGEOM_SPHERE,
                pos=[eye_pos[0], eye_pos[1] + 0.07 * self.radius, eye_pos[2]+0.01],
                size=[0.6 * eye_radius, 0, 0],
                rgba=[0.1, 0.1, 0.1, 1],
                mass = self.mass/10
            )
        # add a camera in between the eyes of the robot
        camera_pos = [0, 0.3 * self.radius, self.height * 1.01]
        eyes_body.add_camera(
            name = 'ego',
            pos = camera_pos,
            xyaxes=[1, 0, 0, 0, 0, 1],
            fovy = 60,
            resolution = self.camera_res,
        )
        # Add fingers
        finger_thickness = 0.25 * self.radius
        finger_upper_length = 1.1 * self.radius
        finger_lower_length = 0.7 * self.radius
        for side in [-1, 1]:
            finger_base_pos = [side * 0.45 * self.radius, 0.1 * self.radius, 0]
            # Finger body
            finger_angle = -np.pi/8 * side
            finger = robot_body.add_body(
                name=f"finger_{side_map[side]}",
                pos=finger_base_pos,
                euler=[0, 0, finger_angle]
            )
            # Finger joint
            finger.add_joint(
                name=f"finger_joint_{side_map[side]}",
                type=mj.mjtJoint.mjJNT_HINGE,
                axis=[0, 0, -1],
                range=[
                    -self.finger_rot_limit_inner if side < 0 else -self.finger_rot_limit_outer,
                    self.finger_rot_limit_outer if side < 0 else self.finger_rot_limit_inner
                ]
            )
            # Upper arm
            finger.add_geom(
                name=f"finger_upper_{side_map[side]}",
                material="plastic",
                type=mj.mjtGeom.mjGEOM_BOX,
                pos=[0, finger_upper_length/2, 0],
                euler=[0, 0, 0],
                size=[finger_thickness/2, finger_upper_length/2, self.height / 2],
                rgba=[*self.robot_color, 1],
                friction=[5.0, 0.005, 0.005],  # High friction for gripping
                mass = self.mass/16, # total finger mass is self.mass/8
                margin=0.002,  # Contact margin
                solref=[0.01, 1],  # Make contacts more rigid
                solimp=[0.95, 0.99, 0.001, 0.5, 2],
                priority=1  # Higher priority for contact handling
            )
            # Forearm body
            forearm_angle = -finger_angle
            forearm_pos = [
                - side * finger_thickness * math.sin(math.pi/8) - side * finger_thickness/6,
                finger_upper_length * math.cos(math.pi/8) + finger_lower_length / 2,
                0
            ]
            forearm = finger.add_body(
                name=f"forearm_{side_map[side]}",
                pos=forearm_pos,
                euler=[0, 0, forearm_angle]
            )
            forearm.add_geom(
                name=f"finger_lower_{side_map[side]}",
                material="plastic",
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[finger_thickness/2, finger_lower_length/2, self.height / 2],
                rgba=[*self.robot_color, 1],
                friction=[5.0, 5.0, 0.005],
                mass = self.mass/16,
                margin=0.002,
                solref=[0.01, 1],
                solimp=[0.95, 0.99, 0.001, 0.5, 2],
                priority=1
            )
        # change the max force for the gripper actuator
        spec.actuators[-1].forcerange = [-4, 4]
        # add two wheels
        wheel_radius = 0.3 * self.radius
        robot_radius = 0.8 * self.radius
        wheel_thickness = 0.1 * self.radius
        for side in [-1,1]:
            wheel_pos = [side * robot_radius, 0, -self.height]
            wheel_body = robot_body.add_body(
                name = f"wheel_{side_map[side]}",
                pos = wheel_pos,
                euler = [0, np.pi/2, 0]
                )
            # White part
            wheel_body.add_geom(
                name=f"wheel_{side_map[side]}",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[wheel_radius, wheel_thickness, 0],
                rgba=[0, 0, 0, 1],
                mass=self.mass/3,
                friction=[5.0, 0.001, 0.001],
                margin=0.002,
                solref=[0.01, 1],
                solimp=[0.95, 0.99, 0.001, 0.5, 2],
                priority=1
            )
            wheel_body.add_joint(
                name=f"joint_wheel_{side_map[side]}",
                type=mj.mjtJoint.mjJNT_HINGE,
                axis=[0, 0, side],
            )
        # additional two caster wheels for stability
        caster_poses = [[0, 1], [0, -1]]
        caster_heights = [-0.99*self.height, -0.99*self.height]
        caster_radius = 0.3* self.radius
        for pose, height in zip(caster_poses, caster_heights):
            caster_pos = [pose[0] * 0.5 * self.radius, pose[1] * 0.5 * self.radius, height]
            caster_body = robot_body.add_body(name=f"caster_wheel_{pose}", pos=caster_pos)
            caster_body.add_geom(
                type=mj.mjtGeom.mjGEOM_SPHERE,
                size=[caster_radius, 0, 0],
                rgba=[0, 0, 0, 1],
                mass = self.mass/20,
                # friction=[0.0001, 0.0001, 0.0001]
            )
            caster_body.add_joint(
                type=mj.mjtJoint.mjJNT_BALL,
            )
        return robot_body
    
    def action_dim(self):
        """Get the action space of the robot."""
        if self.robot_type == 'discrete':
            return 3
        else:
            return len(self.actuators)
    
    def sample_action(self):
        """Sample an action according to the robot specifications."""
        if self.robot_type == 'discrete':
            num_actions = len(ACTION_NUMS_FLAGS_NAMES)
            return np.random.choice(num_actions)
        else:
            # sample a random action for the continuous drive robot
            return np.random.uniform(-4, 4, 3)
    
    def translate_discrete_action(self, action):
        """Get the actuator control values from the discrete action."""
        # get action flag from action id
        ac_flag_ud, ac_flag_lr, ac_flag_grip = ACTION_ID_TO_FLAGS[action]
        action_flag = RobotAction.NONE
        action_flag |= ac_flag_ud
        action_flag |= ac_flag_lr
        action_flag |= ac_flag_grip
        # get the corresponding control values
        rel_turn_angle = 0.0
        target_speed = 0.0
        if action_flag & RobotAction.UP:
            target_speed += 3.0 * self.radius
        if action_flag & RobotAction.DOWN:
            target_speed -= 2.5 * self.radius
        if (action_flag & RobotAction.UP) and (action_flag & RobotAction.DOWN):
            target_speed = 0.0
        if action_flag & RobotAction.LEFT:
            rel_turn_angle += 1.6
        if action_flag & RobotAction.RIGHT:
            rel_turn_angle -= 1.6
        if (action_flag & RobotAction.OPEN):
            # setting target for LEFT finger
            # (for right finger you'll need to flip across main axis)
            target_finger_angle = 0
        elif action_flag & RobotAction.CLOSE:
            target_finger_angle = 10
        return target_speed, rel_turn_angle, target_finger_angle
    
    def get_vel_angle_from_state(self):
        """Get the velocity and angle from the current state."""
        if self.robot_type == 'discrete':
            # Get linear velocity magnitude (use x,y components)
            speed = np.sqrt(self.state.cvel[0]**2 + self.state.cvel[1]**2)
            # Convert quaternion to euler angle for Z rotation
            w = self.state.xquat[0]
            x = self.state.xquat[1]
            y = self.state.xquat[2]
            z = self.state.xquat[3]
            angle = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            return speed, angle
        
    def go_to_home(self):
        return
    
    def get_current_angle(self):
        """Get current angle from robot state."""
        rotation_matrix = self.state.xmat.reshape(3,3)
        return math.atan2(rotation_matrix[1,0], rotation_matrix[0,0])

    def set_position(self, obs, action=None):
        """Set the pose of the robot."""
        # set the position of the robot
        target_pos = obs[:2]
        current_pos = self.get_position(d=3)[:2]
        velocity = (target_pos - current_pos)
        self.actuators[0].ctrl = -velocity[0]
        self.actuators[1].ctrl = -velocity[1]
        # set the orientation of the robot
        target_rotation_matrix = np.array(obs[3:12]).reshape(3,3)
        current_rotation_matrix = self.state.xmat.reshape(3,3)
        # calculate the rotation matrix to align current orientation with target
        rotation_matrix = np.dot(target_rotation_matrix, current_rotation_matrix.T)
        # convert rotation matrix to angle
        # using atan2 to get the angle around the z-axis
        control_signal = math.atan2(rotation_matrix[1,0], rotation_matrix[0,0])
        self.actuators[2].ctrl = control_signal
        # # quat_wxyz = self.matrix_to_mujoco_quaternion(rotation_matrix)
        # # self.joints[0].qpos[3:] = quat_wxyz
        # target_z = math.atan2(rotation_matrix[1,0], rotation_matrix[0,0])
        # current_z = self.get_current_angle()
        # control_signal = target_z - current_z
        # control_signal = (control_signal + np.pi) % (2 * np.pi) - np.pi
        # self.actuators[2].ctrl = control_signal
        # close the gripper if the action is bigger than 9
        if action is not None and action > 9:
            self.actuators[3].ctrl = 10
        else:
            self.actuators[3].ctrl = 0

    def continuous_to_discrete_action(self, action):
        """Convert continuous action to discrete action."""
        discrete_action = 9 if action[2] > 0.0 else 0
        discrete_action += 3 if action[0] > 0.3 else 0
        discrete_action += 6 if action[0] < -0.3 else 0
        discrete_action += 1 if action[1] > 0.3 else 0
        discrete_action += 2 if action[1] < -0.3 else 0
        return discrete_action

    def set_action(self, action):
        """Set the action of the robot."""
        if action is None:
            return
        if self.robot_type == 'discrete':
            if not (isinstance(action, np.int_) or isinstance(action, int)):
                # action = softmax(action)[:len(ACTION_NUMS_FLAGS_NAMES)]
                # action = np.argmax(action)
                action = self.continuous_to_discrete_action(action)
            else:
                action = int(action)
                if action < 0 or action >= len(ACTION_NUMS_FLAGS_NAMES):
                    action = 0
            target_speed, rel_turn_angle, target_finger_angle = self.translate_discrete_action(action)
            current_angle = self.get_current_angle()
            self.actuators[0].ctrl = target_speed * np.cos(current_angle)
            self.actuators[1].ctrl = target_speed * np.sin(current_angle)
            self.actuators[2].ctrl = rel_turn_angle
            self.actuators[3].ctrl = target_finger_angle
        else:
            # for continuous drive robot
            self.actuators[0].ctrl = action[0] * 200
            self.actuators[1].ctrl = action[1] * 200
            target_finger_angle = (np.tanh(action[2]*100)+1) / 2 * 10
            self.actuators[2].ctrl = target_finger_angle

    def get_qpos_qvel(self):
        """Get the position and velocity of the robot."""
        qpos = np.concatenate([j.qpos for j in self.joints if 'freejoint' not in j.name]).round(3)
        qvel = np.concatenate([j.qvel for j in self.joints if 'freejoint' not in j.name]).round(3)
        return qpos, qvel

    def _get_raw_state(self):
        """Get the state of the robot arm."""
        pos = self.get_position(d=2)
        radius = self.scale_size_to_normalized(self.radius)
        # fix the z coordinate to 0.1 to match the offline dataset
        state_dict = {
            'robot': np.concatenate([pos, [0.05], self.state.xmat, [radius, radius]]).round(3),
        }
        return state_dict