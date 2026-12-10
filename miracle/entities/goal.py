import mujoco as mj
from miracle.utils.style import COLOURS_RGB, lighten_rgb
from .base import Entity

import numpy as np
import math

class GoalRegion(Entity):
    """ A class to create a goal region in the environment."""
    def __init__(self, x, y, h, w, colour_name):
        """Initialize the goal region.
        Args:
            x (float): The x coordinate of the goal region.
            y (float): The y coordinate of the goal region.
            h (float): The height of the goal region.
            w (float): The width of the goal region.
            colour_name (str): The colour of the goal region.
        """
        self.init_pos = [x+w/2, y-h/2, 0.0]
        self.init_angle = [0,0,-math.pi/2]
        self.h = h
        self.w = w
        self.collision_radius = float(max(h/2, w/2))
        self.base_colour = lighten_rgb(COLOURS_RGB[colour_name], 1.1)
        self.colour_name = colour_name.value
        self.name = f"goal_{colour_name.value}"

    def setup(self, *args):
        super().setup(*args)
        """ Creat the goal region body."""
        spec = mj.MjSpec()
        spec.compiler.degree = False
        # add plastic materia
        spec.add_material(
            name="plastic",
            specular = 0.1,
            shininess=0.95
        )
        goal_body = spec.worldbody.add_body(name = self.name)
        site = goal_body.add_site(
            name=self.name,
            size=(self.w/2, self.h/2, 0.01),
            rgba=(*self.base_colour, 1),
            type=mj.mjtGeom.mjGEOM_BOX,
            material="plastic",
            group=1  # Put in different collision group
        )
        return goal_body
    
    def check_inside(self, x, y, contain_threshold=0.01):
        h = self.scale_size_to_normalized(self.h)
        w = self.scale_size_to_normalized(self.w)
        c_x,c_y = self.get_position()
        if abs(x-c_x)>(w/2 - contain_threshold) or abs(y-c_y)>(h/2 - contain_threshold):
            return False
        return True
    
    def get_overlapping_ents(self, entities, fully_contained= False):
        """Get the entities that are overlapping with the goal region.
        Args:
            entities (list): list of entities to query over
            fully_contained (bool): set this to True to only return entities that are
                fully contained in the regions. Otherwise, if this is False,
                all entities that overlap the region at all will be returned.
        Returns:
            ents (list): The entities that are overlapping with the goal region.
        """
        ents = []
        for ent in entities:
            entity_pos = ent.get_position()
            entity_size = ent.get_size()
            contain_threshold = 0.5*entity_size if fully_contained else 0.01
            if self.check_inside(*entity_pos, contain_threshold):
                if ent.get_elevation()<0.05: # to handle the robot arm case
                    ents.append(ent)
        return ents

    def _get_raw_state(self):
        """Get the raw state of the goal region."""
        pos = self.get_position(d=2)
        h = self.scale_size_to_normalized(self.h)
        w = self.scale_size_to_normalized(self.w)
        return {
            self.name: np.concatenate([pos, [0.05], self.state.xmat, [h, w]]).round(3)
        }