import abc
import numpy as np
from ..utils.semantic_embedding import SemanticEmbedding

from scipy.spatial.transform import Rotation

# --- sim<->real masked robot-token contract (masked_xy_v1) -------------------
# The robot observation row is [x, y, z, xmat(9), size, size] (14 floats). For
# sim(pointmass)<->real(realrobot) transfer only (x, y) carry information; z,
# rotation, and size are fixed to identical canonical values on BOTH sides (and
# on the demo robot row) so a policy/discriminator cannot key on embodiment-only
# differences. Used by pointmass_robot._get_raw_state, real_robot._get_raw_state,
# and the demo canonicalization in tasks/base.process_obs.
CANON_ROBOT_Z = 0.05
CANON_ROBOT_SIZE = 0.075
_IDENTITY_XMAT = np.array([1., 0., 0., 0., 1., 0., 0., 0., 1.])

def canonicalize_robot_token(token):
    """Return a copy of a 14-float robot token with z/rotation/size canonicalized."""
    t = np.asarray(token, dtype=float).copy()
    t[2] = CANON_ROBOT_Z
    t[3:12] = _IDENTITY_XMAT
    t[12:14] = CANON_ROBOT_SIZE
    return t


class Entity(abc.ABC):
    """Base class for all entities in the environment.
    Handles coordinate transformations between normalized space [-1,1] and arena space.
    """
    @abc.abstractmethod
    def setup(self, arena_center, arena_size, **kwargs):
        """Setup the entity in the simulation."""
        self.arena_center = np.array(arena_center)
        self.arena_size = arena_size / 2
        # Handle initial position
        if hasattr(self, 'init_pos'):
            # flip the axis to match mujoco coordinate system
            # self.init_pos = [self.init_pos[1], -self.init_pos[0], self.init_pos[2]]
            self.init_pos = self.to_arena_coords(self.init_pos)
            self.init_angle = [self.init_angle[0], self.init_angle[1], self.init_angle[2]]
        size_attrs = ['h', 'w', 'shape_radius', 'height', 'thickness', 'radius']
        # Scale size attributes
        for attr in size_attrs:
            if hasattr(self, attr):
                setattr(self, attr, self.scale_size_to_arena(getattr(self, attr)))
        
    def to_arena_coords(self, norm_coords):
        """Convert normalized coordinates [-1,1] to arena coordinates."""
        # reorder the coordinates to match mujoco coordinate system
        norm_coords[:2] = [norm_coords[1], -norm_coords[0]]
        norm_coords = np.array(norm_coords)
        # Scale and translate xy coordinates
        arena_coords = norm_coords.copy()
        arena_coords[:2] = (norm_coords[:2] * self.arena_size) + self.arena_center[:2]
        return arena_coords
    
    def to_normalized_coords(self, arena_coords):
        """Convert arena coordinates to normalized coordinates [-1,1]."""
        arena_coords = np.array(arena_coords)
        # Translate and scale xy coordinates
        norm_coords = arena_coords.copy()
        norm_coords[:2] = (arena_coords[:2] - self.arena_center[:2]) / self.arena_size
        # reorder the coordinates to match magical coordinate system
        norm_coords[:2] = [-norm_coords[1], norm_coords[0]]
        return norm_coords
    
    def scale_size_to_arena(self, size):
        """Scale a size from normalized to arena space."""
        return size * self.arena_size
    
    def scale_size_to_normalized(self, size):
        """Scale a size from arena to normalized space."""
        return size / self.arena_size
    
    def get_position(self, d=2):
        pose = np.array(self.state.xpos)
        pose = self.to_normalized_coords(pose)
        return pose[:d]
        
    def get_elevation(self):
        return 0.0
    
    def get_semantic_state(self, key):
        """Get the semantic embedding of the entity."""
        return SemanticEmbedding.get_embedding(key)

    def get_state(self, rotation_representation='matrix', add_semantics=True):
        """Get the state of the entity in normalized coordinates."""
        raw_state = self._get_raw_state()
        key = list(raw_state.keys())[-1]
        if rotation_representation == 'quaternion':
            xyz, R, size = raw_state[key][:3], raw_state[key][3:12].reshape(3, 3), raw_state[key][12:]
            Q = Rotation.from_matrix(R).as_quat(canonical=True, scalar_first=True)
            raw_state[key] = np.concatenate([xyz, Q, size]).round(3)
        elif rotation_representation == 'tan_h':
            xyz, R, size = raw_state[key][:3], raw_state[key][3:12].reshape(3, 3), raw_state[key][12:]
            # Convert rotation matrix to tangent hyperbolic representation
            tan_h = np.tanh2(R[1,0], R[0,0])
            raw_state[key] = np.concatenate([xyz, tan_h.flatten(), size]).round(3)
        if add_semantics:  # The key of the entity is the last key in the dictionary
            # Concatenate state with semantic embedding
            raw_state[key] = np.concatenate([raw_state[key], self.get_semantic_state(key)]).round(3)
        return raw_state

    @abc.abstractmethod
    def _get_raw_state(self):
        """Get the raw state of the entity without semantic embedding."""
        pass