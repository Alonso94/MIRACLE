from .mobile_robot import MobileRobot
from .robot_arm import RobotArm
from .pointmass_robot import PointMassRobot
from .real_robot import RealRobot
from .car_robot import CarRobot
from .human_size import HumanSizeRobot

MOBILE_TYPES = ['discrete', 'continuous']
ARM_TYPES = [
    'panda', 'xarm7', 'ur5e', 'ur10e', 
    'gen3', 'iiwa14', 'sawyer', 'fr3',
]
HUMAN_SIZE_TYPES = [
    'tiago', 'tiago_dual', 'talos', 'g1',
    'anymal_c', 'spot', 'cassie', 'go2', 
    'op3', 'h1'
]
CAR_TYPES = ['car']

def get_available_robots():
    """Get a list of all available robot types."""
    return MOBILE_TYPES + ARM_TYPES + HUMAN_SIZE_TYPES + CAR_TYPES + ['pointmass', 'realrobot']

class Robot:
    """A factory_class to create a robot in the environment."""
    
    @staticmethod
    def create(robot_type, **kwargs):
        """Factory method to create appropriate robot type
        
        Args:
            robot_type (str): Type of robot to create
            **kwargs: Arguments specific to robot type
        
        Returns:
            MobileRobot, RobotArm, CarRobot or PointMassRobot instance
        """
        if robot_type in MOBILE_TYPES:
            return MobileRobot(robot_type=robot_type, **kwargs)
        elif robot_type in ARM_TYPES:
            return RobotArm(robot_type=robot_type, **kwargs)
        elif robot_type in HUMAN_SIZE_TYPES:
            return HumanSizeRobot(robot_type=robot_type, **kwargs)
        elif robot_type in CAR_TYPES:
            return CarRobot(**kwargs)
        elif robot_type == 'realrobot':
            return RealRobot(**kwargs)
        else:
            return PointMassRobot(**kwargs)