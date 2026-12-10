import mujoco as mj
import math
import numpy as np
from miracle.utils.style import COLOURS_RGB, darken_rgb
from miracle.utils.semantic_embedding import SemanticEmbedding

from miracle.entities.base import Entity
from scipy.spatial.transform import Rotation as R

class CarRobot(Entity):
    """A class to create a car robot with Ackerman steering in the environment."""
    def __init__(self, 
                 radius, 
                 init_pos, 
                 init_angle, 
                 mass=1.0, 
                 height=0.05,
                 camera_res=(64, 64),
                 **kwargs):
        """Initialize the car robot.
        Args:
            radius (float): the radius of the robot (used for collision detection).
            init_pos (tuple): the initial position of the robot (x, y, z).
            init_angle (float): the initial angle of the robot.
            mass (float): the mass of the robot.
            height (float): the height of the robot.
            camera_res (tuple): the resolution of the camera.
        """
        # Basic properties
        self.robot_type = 'car'
        self.embedding = SemanticEmbedding.get_robot_embed('car')
        self.action_type = 'continuous'
        self.radius = 0.05
        self.collision_radius = 1.5 * radius
        self.init_pos = [*init_pos, 0.065]  # Match height with mobile robot
        self.init_angle = [0, 0, init_angle]
        # Ensure minimum mass for stability
        self.mass = max(mass, 2.0)
        self.camera_res = camera_res
        self.robot_color = COLOURS_RGB['grey']
        self.robot_color = darken_rgb(self.robot_color)
        self.name = 'robot'
        self.joint_names = []
        
        # Car-specific dimensions
        self.car_length = 1.0 * self.radius
        self.car_width = 0.7 * self.radius
        self.wheel_radius = 0.1 * self.radius
        self.wheel_width = 0.05 * self.radius
        self.wheelbase = 0.9 * self.radius  # distance between front and rear axles
        self.track_width = 0.8 * self.radius  # distance between left and right wheels
        self.axel_radius = 0.03 * self.radius  # radius of the axel
        self.height = 0.05 * self.radius  # height of the car body
        
        # Max steering angle (in radians)
        self.max_steering_angle = np.pi/4  # 45 degrees
        
        # XML template for the car robot
        self.init_xml = f"""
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
            <actuator>
                <velocity name="throttle" joint="rear_axle" kv="100" gear="1" forcerange="-10 10"/>
                <position name="steering" joint="steering_joint" kp="500" ctrlrange="{-self.max_steering_angle} {self.max_steering_angle}"/>
            </actuator>
        </mujoco>
        """

    def get_size(self):
        """Get the size of the car robot."""
        return self.scale_size_to_normalized(self.radius)
    
    def get_current_angle(self):
        """Get current angle from robot state."""
        rotation_matrix = self.state.xmat.reshape(3, 3)
        return math.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
    
    def setup(self, *args):
        """Create the car robot specification."""
        super().setup(*args)
        self.old_angle = self.init_angle[2]
        # Create robot from XML template
        spec = mj.MjSpec.from_string(self.init_xml)
        spec.compiler.degree = False
        spec.compiler.alignfree = True
        # Add plastic material
        spec.add_material(
            name="plastic",
            specular=0.1,
            shininess=0.8
        )
        # Create car body
        robot_body = spec.worldbody.add_body(name=self.name)
        robot_body.add_freejoint(name="freejoint")
        
        # Main chassis
        robot_body.add_geom(
            name="chassis",
            material="plastic",
            type=mj.mjtGeom.mjGEOM_BOX,
            size=[self.car_length/2, self.car_width/2, self.height],
            rgba=[*self.robot_color, 1],
            mass=self.mass * 0.7,  # 70% of mass is chassis
        )
        
        # Create steering mechanism (front axle)
        front_axle = robot_body.add_body(
            name="front_axle",
            pos=[self.wheelbase/2, 0, -self.height/2]  # Moved below the car
        )
        
        # Add a visible axle bar
        front_axle.add_geom(
            name="front_axle_geom",
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[self.axel_radius, self.track_width/2, 0],
            rgba=[0.4, 0.4, 0.4, 1],  # Dark gray
            mass=self.mass * 0.1,  # 10% of total mass
            euler=[np.pi/2, 0, 0]  # Rotate to align with Y axis
        )
        
        front_axle.add_joint(
            name="steering_joint",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
            range=[-self.max_steering_angle, self.max_steering_angle]
        )
        
        # Create rear axle body for the powered axle
        rear_axle_body = robot_body.add_body(
            name="rear_axle_body",
            pos=[-self.wheelbase/2, 0, -self.height/2]  # Moved below the car
        )
        
        # Add a visible axle bar
        rear_axle_body.add_geom(
            name="rear_axle_geom", 
            type=mj.mjtGeom.mjGEOM_CYLINDER,
            size=[self.axel_radius, self.track_width/2, 0],
            rgba=[0.4, 0.4, 0.4, 1],  # Dark gray
            mass=self.mass * 0.1,  # 10% of total mass
            euler=[np.pi/2, 0, 0]  # Rotate to align with Y axis
        )
        
        # Rear axle joint for power
        rear_axle_body.add_joint(
            name="rear_axle",
            type=mj.mjtJoint.mjJNT_HINGE,
            axis=[0, 1, 0],
        )
        
        # Add wheels
        wheel_positions = [
            # Front wheels (steerable)
            (front_axle, "front_left", [0, self.track_width/2, 0], [np.pi/2, 0, 0]),
            (front_axle, "front_right", [0, -self.track_width/2, 0], [np.pi/2, 0, 0]),
            
            # Rear wheels (powered)
            (rear_axle_body, "rear_left", [0, self.track_width/2, 0], [np.pi/2, 0, 0]),
            (rear_axle_body, "rear_right", [0, -self.track_width/2, 0], [np.pi/2, 0, 0]),
        ]
        
        # Create all wheels
        for parent, name, position, euler in wheel_positions:
            wheel_body = parent.add_body(
                name=f"wheel_{name}",
                pos=position,
                euler=euler
            )
            
            # Add tire geometry
            wheel_body.add_geom(
                name=f"wheel_{name}_geom",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[self.wheel_radius, self.wheel_width, 0],
                rgba=[0.1, 0.1, 0.1, 1],  # Black wheels
                mass=self.mass * 0.1,  # 10% of mass per wheel
                friction=[2.0, 0.005, 0.0005],  # Higher friction for traction
            )
            
            # Add rotation joint for wheels
            wheel_body.add_joint(
                name=f"wheel_{name}_spin",
                type=mj.mjtJoint.mjJNT_HINGE,
                axis=[0, 0, 1],
            )
        
        return robot_body

    def action_dim(self):
        """Get the action space of the car robot."""
        return 2  # throttle and steering
    
    def sample_action(self):
        """Sample an action according to the car robot specifications."""
        # throttle and steering angle
        return np.random.uniform(-1, 1, self.action_dim())
    
    def go_to_home(self):
        """Reset the robot to home position (No-op for car)."""
        return
    
    def set_action(self, action):
        """Set the action of the car robot according to Ackerman steering.
        
        Args:
            action (np.array): [throttle, steering]
                - throttle: [-1, 1] (backward to forward)
                - steering: [-1, 1] (left to right)
        """
        if action is None:
            return
            
        throttle, steering = action
        
        # Scale throttle to appropriate range for the velocity actuator
        throttle_scaled = 5.0 * np.clip(throttle, -1.0, 1.0) 
        
        # Scale steering to max steering angle
        steering_scaled = self.max_steering_angle * np.clip(steering, -1.0, 1.0)
        
        # Apply the actions to actuators
        self.actuators[0].ctrl = throttle_scaled  # throttle
        self.actuators[1].ctrl = steering_scaled  # steering
    
    def get_qpos_qvel(self):
        """Get the position and velocity of the car robot."""
        qpos = np.concatenate([j.qpos for j in self.joints if 'freejoint' not in j.name]).round(3)
        qvel = np.concatenate([j.qvel for j in self.joints if 'freejoint' not in j.name]).round(3)
        return qpos, qvel

    def _get_raw_state(self):
        """Get the state of the car robot."""
        pos = self.get_position(d=3)
        size = self.scale_size_to_normalized(self.radius)
        state_dict = {
            'robot': np.concatenate([pos, self.state.xmat, [size, size]]).round(3),
        }
        return state_dict