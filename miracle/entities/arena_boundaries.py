import mujoco as mj
from .base import Entity
import numpy as np

class ArenaBoundaries(Entity):
    """A class to create the area boundries of the environment."""
    def __init__(self, thickness=0.02, height=0.1):
        """Initialize the arena boundries.
        Args:
            center (tuple): The center of the area boundries.
            side_length (float): The side length of the area boundries.
            thickness (float, optional): The thickness of the area boundries. Defaults to 0.1.
        """
        self.thickness = thickness
        self.height = height

    def compute_geometry(self, area_center, side_length):
        """Compute the geometry of the area boundries."""
        self.center = area_center
        self.side_length = side_length
        self.bottom = area_center[1] - side_length / 2
        self.top = area_center[1] + side_length / 2
        self.left = area_center[0] - side_length / 2
        self.right = area_center[0] + side_length / 2
        self.wall_centers = [
            (self.center[0], self.bottom - self.thickness / 2, self.height),
            (self.center[0], self.top + self.thickness / 2, self.height),
            (self.left - self.thickness / 2, self.center[1], self.height),
            (self.right + self.thickness / 2, self.center[1], self.height),
        ]
        self.wall_rotations = [
            np.pi/2,
            np.pi/2,
            0,
            0,
        ]

    def setup(self, *args):
        super().setup(*args)
        self.compute_geometry(*args)
        """Add the area boundries to the environment, each as a body."""
        spec = mj.MjSpec()
        spec.compiler.degree = False
        arena_body = spec.worldbody.add_body(name="boundaries")
        i = 0
        for center, rotation in zip(self.wall_centers, self.wall_rotations):
            wall_body = arena_body.add_body(name=f"wall_{i}", pos=center, euler=[0,0,rotation])
            wall_body.add_geom(
                type=mj.mjtGeom.mjGEOM_BOX,
                size=(self.thickness/2, self.side_length/2, self.height),
                rgba=(0, 0, 0, 1),
                margin=0.002,
                solref=[0.01, 1],
                solimp=[0.95, 0.99, 0.001, 0.5, 2],
                priority=1
            )
            i += 1
        return arena_body
    
    def _get_raw_state(self):
        pass
        