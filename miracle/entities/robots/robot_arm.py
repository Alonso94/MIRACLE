import os
import math
import numpy as np
import mujoco as mj
from importlib import import_module
from miracle.utils.semantic_embedding import SemanticEmbedding

from miracle.entities.base import Entity

robot_prop = {
    'panda': {
        'qpos': [0.5, 0.3, 0.0, -2.57079, 0.0, 2.77079, -0.7853, 0.04, 0.04],
        'ctrl': [0.5, 0.3, 0.0, -2.57079, 0.0, 2.77079, -0.7853, 255.0]
    },
    'xarm7': {
        'qpos': [0.5, -0.247, 0.0, 0.909, 0.0, 1.15644, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        'ctrl': [0.5, -0.247, 0.0, 0.909, 0.0, 1.15644, 0.0, 0.0]
    },
    'ur5e': {
        'qpos': [-2.2, -1.5708, 1.5708, -1.5708, -1.5708, 0,],
        'ctrl': [-2.2, -1.5708, 1.5708, -1.5708, -1.5708, 0],
        'gripper': 'robotiq_2f85_v4', # Robotiq2f85 gripper
    },
    'ur10e': {
        'qpos': [-2.2, -1.5708, 1.5708, -1.5708, -1.5708, 0],
        'ctrl': [-2.2, -1.5708, 1.5708, -1.5708, -1.5708, 0],
        'gripper': 'robotiq_2f85_v4', # Robotiq2f85 gripper
    },
    'gen3': {
        'qpos': [0, 0.26179939, 3.14159265, -2.26892803, 0, 0.95993109, 1.57079633],
        'ctrl': [0, 0.26179939, 3.14159265, -2.26892803, 0, 0.95993109, 1.57079633],
        'gripper': 'robotiq_2f85_v4',
    },
    'iiwa14': {
        'qpos': [0, 0.785398, 0, -1.5708, 0, 0, 0],
        'ctrl': [0, 0.785398, 0, -1.5708, 0, 0, 0],
        'gripper': 'robotiq_2f85_v4',
    },
    'sawyer': {
        'qpos': [0.0, -1.58, 0.0, 2.38, 0.0, 0.57, 3.3161, 0.0, 0.0],
        'ctrl': [0.0, -1.58, 0.0, 2.38, 0.0, 0.57, 3.3161],
        'gripper': 'robotiq_2f85_v4',
    },
    'fr3': {
        'qpos': [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, 0.7853, 0.04, 0.04],
        'ctrl': [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, 0.7853, 0.04, 0.04],
        'gripper': 'robotiq_2f85_v4',
    },
}

class RobotArm(Entity):
    """
    A class to create a robot arm in the environment.
    Importing its xml file if it does not exist.
    """
    def __init__(self, robot_type, camera_res = (64, 64),
                 base_pos_norm=None, base_euler=None, **kwargs):
        """
        Initialize the robot arm.
        Args:
            robot_type (str): the type of the robot arm.
            base_pos_norm (seq|None): base mount position in NORMALIZED arena
                coords (Entity.setup converts to world). Default mirrors a real
                tabletop arm: just BEYOND the +y wall (the robot side, matching
                the physical Franka mount and the perception frame), centred.
            base_euler (seq|None): base mount orientation (rad). Default faces the
                arm INTO the arena (-y), so it reaches the play area like the real
                cell instead of standing in the middle of the workspace.
        """
        self.robot_type = robot_type
        self.embedding = SemanticEmbedding.get_robot_embed(robot_type)
        self.action_type = 'continuous'
        self.camera_res = camera_res
        self.name = 'robot'
        # +y is the robot side: physical +y -> normalized x=-1 (see the arena
        # coordinate convention), so the mount sits just past normalized x=-1.
        self.init_pos = list(base_pos_norm) if base_pos_norm is not None \
            else [-1.30, 0.0, 0.0]
        self.init_angle = list(base_euler) if base_euler is not None \
            else [0.0, 0.0, -math.pi / 2]
        self.actuator_limits = []
    
    def get_size(self):
        return 0.1 # consider a sphere around the end effector
    
    def get_elevation(self):
        return self.state.xpos[2]

    def get_xml_file_path(self, robot_type):
        """Import the xml file of the robot arm from robot_description repository."""
        # Load robot description
        robot_description = f"{robot_type}_mj_description"
        module = import_module(f"robot_descriptions.{robot_description}")
        package_path = module.PACKAGE_PATH
        robot_mjcf_path = module.MJCF_PATH
        file_name = robot_mjcf_path.split('/')[-1]
        # check if there exists an mjx file
        if os.path.exists(package_path+'/mjx_'+file_name):
            robot_mjcf_path = package_path+'/mjx_'+file_name
        return robot_mjcf_path

    def setup(self, *args):
        super().setup(*args)
        """Create the robot arm specification."""
        robot_xml = self.get_xml_file_path(self.robot_type)
        spec = mj.MjSpec.from_file(robot_xml)
        robot_body = spec.worldbody
        robot_body = robot_body.first_body()
        robot_body.name = self.name
        robot_body.pos = [0,0,0]
        # remove all the keyframes
        while spec.keys:
            spec.delete(spec.keys[-1])
        # add an ego camera near the end-effector site
        camera_spec = mj.MjSpec()
        camera_body = camera_spec.worldbody.add_body(name='camera')
        camera_body.add_camera(
                name = 'ego',
                pos = [0.05, 0, -0.03],
                xyaxes = [1, 0, 0, 0, -1, 0],
                fovy = 90,
                resolution = self.camera_res,
            )
        ee_site = robot_body.find_all(mj.mjtObj.mjOBJ_SITE)[0]
        if 'gripper' in robot_prop[self.robot_type]:
            gripper_xml = self.get_xml_file_path(robot_prop[self.robot_type]['gripper'])
            gripper_spec = mj.MjSpec.from_file(gripper_xml)
            gripper_body = gripper_spec.worldbody
            ee_site.attach_body(gripper_body, '', 'gripper')
            # move the end-effector site to the gripper
            ee_site.pos = [0, 0.25, 0]
            robot_prop[self.robot_type]['qpos'] += [0]*6
            robot_prop[self.robot_type]['ctrl'] += [0]
        ee_site.attach_body(camera_body, '', 'ego')
        return robot_body
    
    def action_dim(self):
        """Get the action space of the robot."""
        return len(self.actuators)
    
    def go_to_home(self):
        """Set the robot arm to its home position."""
        for i, joint in enumerate(self.joints):
            joint.qpos = robot_prop[self.robot_type]['qpos'][i]
        for i, actuator in enumerate(self.actuators):
            actuator.ctrl = robot_prop[self.robot_type]['ctrl'][i]
    
    def sample_action(self):
        """Sample an action for the robot arm."""
        action = []
        # sample action depending on actuator limits
        for limits in self.actuator_limits:
            action.append(np.random.uniform(limits[0], limits[1]))
        return action
    
    def set_action(self, action):
        """Set the action for the robot arm."""
        for i, limit in enumerate(self.actuator_limits):
            self.actuators[i].ctrl = np.clip(action[i], limit[0], limit[1])

    def get_qpos_qvel(self):
        """Get the position and velocity of the car robot."""
        qpos = np.concatenate([j.qpos for j in self.joints if 'freejoint' not in j.name]).round(3)
        qvel = np.concatenate([j.qvel for j in self.joints if 'freejoint' not in j.name]).round(3)
        return qpos, qvel

    def _get_raw_state(self):
        """Get the state of the robot arm."""
        pos = self.get_position(d=3)
        size = self.scale_size_to_normalized(0.4) # consider a sphere around the end effector
        state_dict = {
            'robot': np.concatenate([pos, self.state.xmat, [size, size]]).round(3),
        }
        return state_dict
