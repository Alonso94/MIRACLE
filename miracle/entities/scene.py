import mujoco as mj

class Scene:
    """A class to create the scene of the environment.
        Where we add the ground, lights, cameras ...
    """
    def __init__(self):
        pass

    def setup(self, ground_color=(0.9, 0.9, 0.9), camera_res = (480, 480),
                    arena_center=(0, 0, 0), arena_side_length=1):
        """ Create the scene spec with the ground, lights, cameras ...
        Args:
            ground_color (tuple, optional): The color of the ground. Defaults to (0.9, 0.9, 0.9).
            camera_res (tuple, optional): The resolution of the camera. Defaults to (640, 480).
            arena_center (tuple, optional): The center of the arena. Defaults to (0, 0, 0).
            arena_side_length (int, optional): The side length of the arena. Defaults to 1.
        """
        spec = mj.MjSpec()
        # set the angles unit to radians and the coordinates local
        spec.compiler.degree = False
        spec.option.noslip_iterations = 10
        # add gravity
        spec.option.gravity = [0, 0, -9.81]
        # add the ground plane
        spec.worldbody.add_geom(
            type=mj.mjtGeom.mjGEOM_PLANE,
            pos=arena_center,
            size=(arena_side_length+3, arena_side_length+3, 0.1),
            rgba=(*ground_color,1),
        )
        # add light
        spec.worldbody.add_light(
            name="top",
            pos=[*arena_center[:2], 2],
            dir=[0, 0, -1],
            type=mj.mjtLightType.mjLIGHT_DIRECTIONAL
        )
        if arena_side_length > 1:
            allo_camera_pos = [*arena_center[:2], 1.5 * arena_side_length]
            film_camera_pos = [0.7*arena_side_length, 0, 0.6*arena_side_length]
        else:
            allo_camera_pos = [*arena_center[:2], arena_side_length]
            film_camera_pos = [1.6 * arena_side_length, 0, 1.3 * arena_side_length]
        # add a top down camera
        spec.worldbody.add_camera(
            name = 'allo',
            pos = allo_camera_pos,
            xyaxes = [0, -1, 0, 1, 0, 0],
            fovy = 60,
            resolution = camera_res,
        )
        # add a film camera that we can move when capturing the video
        spec.worldbody.add_camera(
            name = 'film',
            pos = film_camera_pos,
            xyaxes = [0, 1, 0, -1, 0, 1],
            fovy = 60,
            resolution = (640, 640),
        )
        return spec


