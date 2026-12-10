# import os
# os.environ['MUJOCO_GL'] = 'egl'  # Add at the very top of the file

import numpy as np
import abc

import mujoco as mj
import mujoco.viewer as mjv
import miracle.entities as en
from miracle.tasks.reward_calculator import RewardCalculator
from miracle.utils.style import ARENA_ZOOM_OUT, COLOURS_RGB, lighten_rgb

import matplotlib.pyplot as plt
# import matplotlib
# matplotlib.use('QtAgg')

from pygments import highlight
from pygments.formatters import Terminal256Formatter
from pygments.lexers import XmlLexer

def print_xml(xml_string):
    # # save highlighted xml to a file
    # with open('model.xml', 'w') as f:
    #     f.write(xml_string)
    formatter = Terminal256Formatter(style='lovelace')
    lexer = XmlLexer()
    highlighted = highlight(xml_string, lexer, formatter)
    print(highlighted)

class BaseEnv(abc.ABC):
    ARENA_CENTER = (0.5, 0.0, 0.0)
    ARENA_SIZE = 0.8
    BORDER_HEIGHT = 0.1

    def __init__(self,
                 res_hw=(256, 256),
                 phys_steps=100,
                 max_episode_steps=200,
                 obs_type='state',
                 add_semantics=True,
                 rotation_representation='matrix',
                 strip_state=True,
                 settle_steps=100,
                 force_phys_steps=False,
                 dense_reward=False,
                 ):
        self.res_hw = res_hw
        self.max_episode_steps = max_episode_steps
        self.renderer = None
        self.obs_type = obs_type
        self.add_semantics = add_semantics
        self.rotation_representation = rotation_representation
        self.strip_state = strip_state
        self.continuous_phys_steps = phys_steps
        self.phys_steps = phys_steps
        self.settle_steps = settle_steps
        self.force_phys_steps = force_phys_steps
        self.dense_reward = dense_reward
        self.reward_calculator = RewardCalculator()

        self.qpos_dim = 30
        self.qvel_dim = 30

        self.task = None
        self._entities = []
        self._spec = None
        self._robot = None
        self.viewer = None

        self._renderer_context = None
        self.human_size = False
        self.setup()

    def register_task(self, task, robot_type, **kwargs):
        """Register the task with this environment. 
        This is useful for multitask environments."""
        self.task = task
        self.max_episode_steps = task.max_episode_steps
        task.register_env(self, robot_type, **kwargs)
        if robot_type in en.HUMAN_SIZE_TYPES:
            self.task.SHAPE_RAD = 0.03
            self.task.HEIGHT = 0.03
            if not self.human_size:
                self.human_size = True
                self.ARENA_CENTER = (0, 0, 0)
                self.ARENA_SIZE = 4
                self.BORDER_HEIGHT = 0.1
                self.setup()
        else:
            self.task.SHAPE_RAD = self.task.ROBOT_RAD * 0.6
            self.task.HEIGHT = 0.1
            if self.human_size:
                self.human_size = False
                self.ARENA_CENTER = (0.5, 0.0, 0.0)
                self.ARENA_SIZE = 0.8
                self.BORDER_HEIGHT = 0.1
                self.setup()
        if robot_type == 'discrete' and not self.force_phys_steps:
            self.phys_steps = 100
        else:
            self.phys_steps = self.continuous_phys_steps

    def add_entities(self, entities):
        """Adds a list of entities to the current entities list and sets it up.
        Only intended to be used from within on_reset(). Needs to be called for
        every created entity or else they will not be added to the spec!

        Args:
            entities (en.Entity): the entity to add."""
        i = 0
        for entity in entities:
            # attach the entity to the spec
            entity_body = entity.setup(self.ARENA_CENTER, self.ARENA_SIZE)
            entity_frame = self._spec.worldbody.add_frame(pos = entity.init_pos, euler = entity.init_angle)
            entity_body = entity_frame.attach_body(entity_body, '', f'_{i}')
            # Add body directly to worldbody with combined position/orientation
            entity.body_name = entity_body.name
            entity.name = entity.body_name
            if 'robot' in entity.name:
                self._robot = entity
                sites = entity_body.find_all(mj.mjtObj.mjOBJ_SITE)
                if len(sites) > 0:
                    entity.ee_site = sites[0]
                camera = entity_body.find_all(mj.mjtObj.mjOBJ_CAMERA)
                if len(camera) > 0:
                    entity.ego_camera_name = camera[0].name
            elif not isinstance(entity, en.GoalRegion):
                entity_body.add_freejoint()
            self._entities.append(entity)
            i+=1
        self.task.map_entities()

    def _build_spec(self):
        """Build a fresh mjSpec containing the scene and arena."""
        self._robot = None
        self._entities = []
        background_colour = lighten_rgb(COLOURS_RGB['grey'], times=4)
        scene = en.Scene()
        self._spec = scene.setup(ground_color=background_colour,
                                    arena_center=self.ARENA_CENTER,
                                    arena_side_length= self.ARENA_SIZE,
                                    camera_res=self.res_hw)
        self._spec.copy_during_attach = True
        # set up arena
        arena = en.ArenaBoundaries(thickness=0.01,
                                    height=self.BORDER_HEIGHT)
        arena_body = arena.setup(self.ARENA_CENTER, self.ARENA_SIZE)
        # connect the two specs
        arena_frame = self._spec.worldbody.add_frame()
        arena_body = arena_frame.attach_body(arena_body, 'arena_', '')

    def setup(self):
        self.close()
        self._episode_steps = 0
        # delete old entities/spec
        self._spec = None
        self._build_spec()
        # initialise the physics engine
        self.model = self._spec.compile()
        self.data = mj.MjData(self.model)
        # print_xml(self._spec.to_xml())

    def remove_entities(self):
        """Remove all entities from the environment. This is useful for
        multitask environments where we want to switch between tasks."""
        for entity in self._entities:
            entity_body=self._spec.body(entity.body_name)
            self._spec.delete(entity_body)
        self._entities = []
        if hasattr(self._spec, 'meshes'):
            for mesh in list(self._spec.meshes):
                self._spec.delete(mesh)
        if hasattr(self._spec, 'textures'):
            for texture in list(self._spec.textures):
                self._spec.delete(texture)
        if hasattr(self._spec, 'materials'):
            for material in list(self._spec.materials):
                self._spec.delete(material)

    def reset(self):
        self._episode_steps = 0
        # print("Resetting environment to task: ", self.task.name, 'with robot: ', self.task.robot_type)
        # build spec from scratch to remove entities from previous task
        self._spec = None
        self._build_spec()
        entities = self.task.generate_entities()
        if self.task.real_reset_jitter:
            entities = self.task.apply_real_reset_jitter(entities)
        if self.task.reset_poses:
            entities = self.task.apply_reset_poses(entities)
        self.add_entities(entities)

        assert 'robot' in self._robot.name
        assert len(self._entities) >= 1

        # compile a fresh model
        self.model = self._spec.compile()
        self.data = mj.MjData(self.model)

        # free the renderer
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception as e:
                print(f"Error closing renderer: {e}")
            self.renderer = None

        if self.viewer:
            self.viewer.close()
            import time
            time.sleep(0.1)
            self.viewer = mjv.launch_passive(self.model, self.data)

        for entity in self._entities:
            entity_body = self._spec.body(entity.body_name)
            entity.state = self.data.bind(entity_body)
        # handle the case of the robot arm
        if isinstance(self._robot, en.RobotArm):
            self._robot.state=self.data.bind(self._robot.ee_site)

        # bind robot joints
        self._robot.joints = []
        spec_joints = self._spec.joints
        self._robot.joints = [self.data.bind(joint) for joint in spec_joints if len(joint.name)>0]
        # bind robot actuators
        actuators = self._spec.actuators
        self._robot.actuator_limits = []
        for actuator in actuators:
            limits = actuator.ctrlrange
            if limits[0] == 0 and limits[1] == 0:
                limits = [-1, 1]
            self._robot.actuator_limits.append(limits)
        self._robot.actuators=[]
        for actuator in actuators:
            self._robot.actuators.append(self.data.bind(actuator))
        self._robot.go_to_home()
        
        for _ in range(self.settle_steps):
            mj.mj_step(self.model, self.data)

        # Propagate qpos -> xpos/xmat before reading the observation. mj_step
        # already does this when settle_steps > 0, but the real-world env uses
        # settle_steps == 0 (it reads poses instead of stepping physics); without
        # this the rotation matrices stay zero and the quaternion state
        # conversion fails ("Non-positive determinant"). No-op when settled.
        mj.mj_forward(self.model, self.data)

        # print_xml(self._spec.to_xml())

        obs = self.get_obs()
        qpos, qvel = self.get_qpos_qvel()

        obs= {
            'observation': obs, 
            'task_embedding': self.task.embedding,
            'robot_embedding': self._robot.embedding,
            'qpos': qpos,
            'qvel': qvel,
        }

        info = {
            'task': self.task.name, 'robot': self._robot.robot_type, 'robot_action_dim': self._robot.action_dim(),
        }

        eval_score = self.task.score_on_end_of_traj()
        info.update(eval_score=self.task.success_indicator(eval_score), raw_eval_score=eval_score)
        if self.dense_reward:
            info.update(self.reward_calculator.reset(self.task, eval_score))

        return obs, info
    
    def step_demo(self):
        if self._episode_steps == 0 or len(self.actions) == 0:
            self.robot_traj, self.actions = self.task.get_demo()
        action = self.actions.pop(0)
        robot_pos = self.robot_traj.pop(0)
        # return self.step(action)
        self._robot.set_position(robot_pos, action)
        return self.step(None)

    def step(self, action):
        control_prev = None
        if self.dense_reward:
            control_prev = self.reward_calculator.begin_step(self.task)

        self._robot.set_action(action)

        for _ in range(self.phys_steps):
            mj.mj_step(self.model, self.data)

        self._episode_steps += 1
        # Miracle doesn't allow early termination
        terminated = False
        truncated = self._episode_steps >= self.max_episode_steps
        eval_score = self.task.score_on_end_of_traj()
        reward = eval_score

        obs = self.get_obs()
        qpos, qvel = self.get_qpos_qvel()
        obs= {
            'observation': obs, 
            'task_embedding': self.task.embedding,
            'robot_embedding': self._robot.embedding,
            'qpos': qpos,
            'qvel': qvel,
        }
        info = {
            'task': self.task.name, 'robot': self._robot.robot_type, 'robot_action_dim': self._robot.action_dim(),
        }

        info.update(eval_score=self.task.success_indicator(eval_score), raw_eval_score=eval_score)
        if self.dense_reward:
            reward, reward_info = self.reward_calculator.step(
                self.task,
                eval_score,
                control_prev,
            )
            info.update(reward_info)

        return obs, reward, terminated, truncated, info
        
    def get_obs(self):
        if self.obs_type == 'state':
            obs = self.get_state_obs()
            if self.strip_state:
                obs = np.stack([v for k, v in obs.items()], axis=0)
            return obs
        else:
            return self.render(camera_name=self.obs_type)
    
    def get_qpos_qvel(self):
        q_pos, qvel = self._robot.get_qpos_qvel()
        if len(q_pos) < self.qpos_dim:
            q_pos = np.pad(q_pos, (0, self.qpos_dim - len(q_pos)), mode='constant', constant_values=0)
        if len(qvel) < self.qvel_dim:
            qvel = np.pad(qvel, (0, self.qvel_dim - len(qvel)), mode='constant', constant_values=0)
        return q_pos, qvel
        
    def get_state_obs(self):
        obs = {}
        for entity in self._entities:
            obs.update(entity.get_state(self.rotation_representation, add_semantics=self.add_semantics))
        return obs

    def render(self, camera_name=None):
        """Render the environment
        Args:
            mode (str): 'human' or 'rgb_array'
            camera_name (str): 'allo', 'ego', or 'free' for different viewpoints
        """
        # # the commented block is used only for testing mujoco models
        # with mjv.launch(self.model, self.data) as viewer:
        #     while True:
        #         viewer.render()
        #         if viewer.window.closed:
        #             break
        if camera_name is None:
            if self.viewer is None:
                self.viewer = mjv.launch_passive(self.model, self.data)
            self.viewer.sync()
            return None
        
        if self.renderer is None:
            self._setup_renderer()
        
        if self.renderer is not None:
            try:
                if self._renderer_context is not None:
                    self._renderer_context.make_current()
                
                if camera_name == 'ego' and hasattr(self._robot, 'ego_camera_name'):
                    camera = self._robot.ego_camera_name
                else:
                    camera = camera_name
                
                self.renderer.update_scene(self.data, camera=camera)
                return self.renderer.render()
            except Exception as e:
                print(f"Rendering error: {e}")
                return np.zeros((*self.res_hw, 3), dtype=np.uint8)
        
        return np.zeros((*self.res_hw, 3), dtype=np.uint8)
    
    def render_trajs(self, gt_traj, predicted_trajs=None):
        initial_image = self.render(camera_name='allo')
        dpi = 100
        fig_size = initial_image.shape[0] / dpi
        fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
        ax = plt.gca()
        ax.imshow(initial_image)
        
        all_keys = [entity.name for entity in self._entities if entity.name != 'robot']
        robot_key = 'robot'
        object_keys = [k for k in all_keys if k != robot_key]
        
        # Define base colors
        colors = [COLOURS_RGB['grey']]  # Robot color
        for key in object_keys:
            color_name = next((c for c in COLOURS_RGB.keys() if c in key.lower()), 'blue')
            colors.append(COLOURS_RGB[color_name])

        if len(gt_traj.shape) < 4:
            traj = np.expand_dims(traj, axis=0)
        n_demos = gt_traj.shape[0]
        
        # Plot ground truth trajectories
        for i, (key, color) in enumerate(zip(all_keys, colors)):
            for d in range(n_demos):
                # Convert from [-1,1] to image coordinates and flip y-axis
                traj = gt_traj[d,:,i]
                traj_x = (traj[:,0] + 1) * initial_image.shape[1] / 2
                traj_y = (-traj[:,1] + 1) * initial_image.shape[0] / 2
                
                plt.plot(traj_x, traj_y, color=color, alpha=0.5, linewidth=2)
                plt.scatter(traj_x, traj_y, color=color, s=10, alpha=0.3)

        # Plot predicted trajectories if available
        if predicted_trajs is not None:
            for i, (key, color) in enumerate(zip(all_keys, colors)):
                # Create lighter version of the color for predictions
                lighter_color = lighten_rgb(color, times=2)
                
                for d in range(len(predicted_trajs)):
                    traj = predicted_trajs[d,:,i]
                    traj_x = (traj[:,0] + 1) * initial_image.shape[1] / 2
                    traj_y = (-traj[:,1] + 1) * initial_image.shape[0] / 2
                    
                    plt.plot(traj_x, traj_y, color=lighter_color, alpha=0.5, linewidth=2, 
                            linestyle='--')
                    plt.scatter(traj_x, traj_y, color=lighter_color, s=10, alpha=0.3)
        
        plt.axis('off')
        plt.tight_layout(pad=0)
        
        # Convert figure to image array
        fig.canvas.draw()
        data = np.frombuffer(fig.canvas.tostring_argb(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        img = data.reshape((h, w, 4))[..., 1:]
        # plt.show()
        plt.close()
        return img

    def sample_action(self):
        return self._robot.sample_action()

    def close(self):
        """Clean up resources properly"""
        try:
            if self.viewer:
                self.viewer.close()
                self.viewer = None
        except Exception as e:
            print(f"Error closing viewer: {e}")

        try:
            if self.renderer:
                self.renderer.close()
                self.renderer = None
        except Exception as e:
            print(f"Error closing renderer: {e}")

        if self._renderer_context is not None:
            try:
                self._renderer_context.free()
            except:
                pass
            self._renderer_context = None

        if hasattr(self, 'model'):
            self.model = None
        if hasattr(self, 'data'):
            self.data = None

    def __del__(self):
        """Ensure cleanup when object is deleted"""
        self.close()

    def _setup_renderer(self):
        """Setup renderer with proper context management"""
        if self.renderer is None:
            try:
                self.renderer = mj.Renderer(self.model, *self.res_hw)
            except Exception as e:
                print(f"Failed to create renderer: {e}")
                self.renderer = None
