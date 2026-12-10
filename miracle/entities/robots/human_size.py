import os
import numpy as np
import mujoco as mj
from importlib import import_module
from miracle.utils.semantic_embedding import SemanticEmbedding

from miracle.entities.base import Entity

robot_prop = {}

class HumanSizeRobot(Entity):
    """
    A class to create a robot arm in the environment.
    Importing its xml file if it does not exist.
    """
    def __init__(self, robot_type, init_pos, init_angle, camera_res = (64, 64), **kwargs):
        """
        Initialize the robot arm.
        Args:
            robot_type (str): the type of the robot arm.
        """
        self.robot_type = robot_type
        self.embedding = SemanticEmbedding.get_robot_embed(robot_type)
        self.action_type = 'continuous'
        self.camera_res = camera_res
        self.name = 'robot'
        self.collision_radius = 0.5
        self.init_pos = [*init_pos, 0.065]
        self.init_angle = [0,0,-init_angle]
        self.actuator_limits = []
    
    def get_size(self):
        return 0.1 # consider a sphere around the end effector
    
    def get_elevation(self):
        return self.state.xpos[2]

    def get_xml_file_path(self, robot_type):
        """Import the xml file of the robot arm from robot_description repository."""
        # Load robot description
        robot_description = f"{robot_type}_mj_description"
        try:
            module = import_module(f"robot_descriptions.{robot_description}")
        except ModuleNotFoundError:
            module = import_module(f"miracle.entities.robots.models.{robot_description}")
        package_path = module.PACKAGE_PATH
        robot_mjcf_path = module.MJCF_PATH
        file_name = robot_mjcf_path.split('/')[-1]
        # check if there exists an mjx file
        if os.path.exists(package_path+'/mjx_'+file_name):
            robot_mjcf_path = package_path+'/mjx_'+file_name
        return robot_mjcf_path

    def setup(self, *args):
        super().setup(*args)
        robot_xml = self.get_xml_file_path(self.robot_type)
        spec = mj.MjSpec.from_file(robot_xml)
        robot_body = spec.worldbody
        robot_body = robot_body.first_body()
        robot_body.name = self.name
        # remove all the keyframes
        while spec.keys:
            spec.delete(spec.keys[-1])
        # # add an ego camera near the end-effector site
        # camera_body = robot_body.add_body(name='camera')
        # camera_body.add_camera(
        #         name = 'ego',
        #         pos = [0.05, 0, -0.03],
        #         xyaxes = [1, 0, 0, 0, -1, 0],
        #         fovy = 90,
        #         resolution = self.camera_res,
        #     )
        # ee_site = robot_body.find_all(mj.mjtObj.mjOBJ_SITE)[0]
        # ee_site.attach_body(camera_body, '', 'ego')
        # # remove the old camera from the robot body - keep only the attached one
        # spec.detach_body(camera_body)
        return robot_body
    
    def action_dim(self):
        """Get the action space of the robot."""
        return len(self.actuators)
    
    def go_to_home(self):
        """Set the robot arm to its home position."""
        if self.robot_type not in robot_prop:
            return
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
        pos = self.get_position(d=2)
        size = self.scale_size_to_normalized(0.4)
        state_dict = {
            'robot': np.concatenate([pos, [0.05], self.state.xmat, [size, size]]).round(3),
        }
        return state_dict
