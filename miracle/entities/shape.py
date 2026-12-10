import mujoco as mj
import math
import numpy as np
from miracle.utils.style import COLOURS_RGB, darken_rgb, lighten_rgb
from .utils import SHAPE_TYPES, SHAPE_COLOURS, ShapeType, ShapeColour
from .base import Entity

class Shape(Entity):
    """A class to create a shape in the environment."""
    def __init__(self,
                 shape_type,
                 colour_name,
                 shape_radius,
                 init_pos,
                 init_angle,
                 mass=0.5,
                 height = 0.1,
                 static = False,
                 transfer_radius=None):
        """Initialize the shape.
        Args:
            shape_type (str): the type of the shape.
            colour_name (str): the colour of the shape.
            shape_radius (tuple): the radius of the shape (x, y, z).
            init_pos (tuple): the initial position of the shape (x, y, z).
            init_angle (float): the initial angle of the shape.
            mass (float): the mass of the shape.
            transfer_radius (float|None): if given, the radius used to BUILD the
                MuJoCo geometry, while `shape_radius` continues to be reported by
                `get_size()`. The sim-to-real proxy needs the simulated block to have
                the physical object's contact extent (the printed shapes are inscribed
                around a fixed-size ArUco tag, so their true radii differ per shape and
                differ from the benchmark's shape-independent `SHAPE_RAD`), while the
                observation must keep the size the demonstrations were recorded with --
                otherwise the demo and agent state distributions differ by a constant
                that a discriminator can trivially separate on. Leave None outside the
                proxy: the published benchmark is unaffected.
        """
        self.shape_type = shape_type
        self.colour_name = colour_name.value
        self.colour = COLOURS_RGB[colour_name]
        self.shape_radius = shape_radius
        self.transfer_radius = transfer_radius
        self.collision_radius = 1.1 * shape_radius
        self.init_pos = [*init_pos, height/2]
        self.init_angle = [0, 0, init_angle]
        self.mass = mass
        self.height = height
        self.name = f"{shape_type.value}_{colour_name}"
        self.friction = [0.001, 0.001, 0.001]
        if static:
            self.mass*= 100

    def get_size(self):
        return self.scale_size_to_normalized(self.shape_radius)

    def setup(self, *args):
        """Create the shape specification.

        When `transfer_radius` is set, the geometry is built at that radius and
        `shape_radius` is restored immediately afterwards, so physics uses the physical
        object's extent while `get_size()` keeps reporting the value the demonstrations
        were recorded with. setup() runs on every model rebuild, so the swap is done
        under try/finally to stay re-entrant.
        """
        if self.transfer_radius is None:
            return self._setup(*args)
        original = self.shape_radius
        self.shape_radius = self.transfer_radius
        try:
            return self._setup(*args)
        finally:
            self.shape_radius = original

    def _setup(self, *args):
        super().setup(*args)
        spec = mj.MjSpec()
        spec.compiler.degree = False
        spec.compiler.alignfree = True
        # add plastic materia
        spec.add_material(
            name="plastic",
            specular = 0.1,
            shininess=0.9
        )
        # Create main body for the shape
        shape_body = spec.worldbody.add_body(name=self.name)
        common_props = {
            "material": "plastic",
            "mass": self.mass,
            "rgba": [*self.colour, 1],
        }

        if self.shape_type == ShapeType.SQUARE:
            # Square shape using box geom
            side_len = math.sqrt(math.pi) * self.shape_radius
            shape_body.add_geom(
                name=f"{self.name}_geom",
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[side_len/2, side_len/2, self.height],  # Half-sizes for box
                **common_props
            )

        elif self.shape_type == ShapeType.CIRCLE:
            # Circle shape using cylinder geom
            shape_body.add_geom(
                name=f"{self.name}_geom",
                type=mj.mjtGeom.mjGEOM_CYLINDER,
                size=[self.shape_radius, self.height, 0],  # radius, height, unused
                **common_props
            )

        elif self.shape_type == ShapeType.STAR:
            # Star shape using composite mesh
            star_npoints = 5
            star_out_rad = 1.3 * self.shape_radius
            star_in_rad = 0.5 * star_out_rad
            vertices = [0, 0, self.height, 0, 0, -self.height]
            # Star points
            for i in range(star_npoints * 2):
                radius = star_out_rad if i % 2 == 0 else star_in_rad
                angle = i * math.pi / star_npoints
                x = radius * math.cos(angle)
                y = radius * math.sin(angle)
                vertices.extend([x, y, self.height])  # top vertex
                vertices.extend([x, y, -self.height]) # bottom vertex

            # Generate faces (all triangles in counter-clockwise order)
            faces = []
            n_points = star_npoints * 2
            
            # Top face triangles (pointing up)
            for i in range(n_points):
                v1 = 0  # top center point
                v2 = 2 + (i * 2)  # current top vertex
                v3 = 2 + ((i + 1) % n_points) * 2  # next top vertex
                faces.extend([v1, v2, v3])

            # Bottom face triangles (pointing down)
            for i in range(n_points):
                v1 = 1  # bottom center point
                v2 = 3 + ((i + 1) % n_points) * 2  # next bottom vertex
                v3 = 3 + (i * 2)  # current bottom vertex
                faces.extend([v1, v2, v3])

            # Side faces (two triangles per side)
            for i in range(n_points):
                v1_top = 2 + (i * 2)  # current top vertex
                v2_top = 2 + ((i + 1) % n_points) * 2  # next top vertex
                v1_bottom = 3 + (i * 2)  # current bottom vertex
                v2_bottom = 3 + ((i + 1) % n_points) * 2  # next bottom vertex
                # First triangle
                faces.extend([v1_top, v1_bottom, v2_bottom])
                # Second triangle
                faces.extend([v1_top, v2_bottom, v2_top])

            spec.add_mesh(
                name=f'{self.name}_mesh',
                uservert = vertices,
                userface = faces,
                scale=[1, 1, 1],
            )

            shape_body.add_geom(
                name=f"{self.name}_geom",
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname=f'{self.name}_mesh',
                contype=1,
                conaffinity=1,
                **common_props
            )

        else:  # Regular polygons (TRIANGLE, PENTAGON, HEXAGON, OCTAGON)
            num_sides = {
                ShapeType.TRIANGLE: 3,
                ShapeType.PENTAGON: 5,
                ShapeType.HEXAGON: 6,
                ShapeType.OCTAGON: 8
            }[self.shape_type]
            
            # Adjust size for triangle
            factor = 0.8 if self.shape_type == ShapeType.TRIANGLE else 1.0
            
            # Create vertices for regular polygon
            vertices = [0, 0, self.height, 0, 0, -self.height]
            for i in range(num_sides):
                angle = 2 * math.pi * i / num_sides
                x = factor * self.shape_radius * math.cos(angle)
                y = factor * self.shape_radius * math.sin(angle)
                vertices.extend([x, y, self.height])  # top vertex
                vertices.extend([x, y, -self.height]) # bottom vertex

            spec.add_mesh(
                name=f'{self.name}_mesh',
                uservert = vertices,
                scale=[1, 1, 1],
            )

            shape_body.add_geom(
                name=f"{self.name}_geom",
                type=mj.mjtGeom.mjGEOM_MESH,
                meshname=f'{self.name}_mesh',
                contype=1,
                conaffinity=1,
                **common_props
            )

        # Add damping to make movement more stable
        spec.option.viscosity = 0.1
        spec.option.density = 1.0
        # Performance optimizations
        spec.option.tolerance = 1e-10  # Increase tolerance for faster solving
        spec.option.ls_tolerance = 1e-10
        spec.option.iterations = 50  # Reduce iterations if stable
        spec.compiler.degree = False
        spec.compiler.alignfree = True
        spec.compiler.fitaabb = False  # Disable automatic bounding box fitting
        # Additional physics optimizations
        spec.option.cone = 0  # Use pyramidal friction cone (faster)
        spec.option.jacobian = 1  # Use sparse Jacobian (faster for many objects)
        return shape_body
    
    def _get_raw_state(self):
        """Get the state of the entity.
        Returns:
            dict: Contains position (x,y) and orientation as a dictionary
        """
        pos = self.get_position(d=2)
        size = self.scale_size_to_normalized(self.shape_radius)
        state_dict = {
            self.name: np.concatenate([pos, [0.05], self.state.xmat, [size, size]]).round(3)
        }
        return state_dict