from .tasks import *
from .base_env import BaseEnv

import gymnasium as gym

import random
import numpy as np

DEFAULT_RES = (384, 384)
LOW_RES = (96, 96)

class MiracleGym(gym.Env):
     
    metadata = {
        "render_modes": [
            "rgb_array",
        ],
        "render_fps": 50,
    }
     
    def __init__(self, tasks=['MoveToRegion'], robot_types=['discrete'], obs_type='state', 
                    add_semantics=True, rotation_representation='matrix', 
                    res='default', physics_steps=50, settle_steps=50,
                    dense_reward=False, **kwargs):
        """Container to initialize multiple environments with random switching

        Args:
            tasks (list): Names of tasks that we want to add to the task stack
                Available tasks: [MoveToRegion, MoveToCorner, MatchRegions, MakeLine, 
                                    FixColour, FindDupe, ClusterColour, ClusterShape]
            robot_types (list): List of the robot type(s) to be used in environments
                Available (tested) options: [discrete, continuous, panda, xarm7]
            obs_type (str): observation type either state or image observation
                Available options: [state, allo, ego]
            add_semantics (bool): whether to add semantics to the state observations
            rotation_representation (str): representation of the rotation matrix
                Available options: [matrix, quaternion]
            res (str): resolution of the image observation
                Available options: [low (96,96), high(384, 384)]
        """
        self.task_names = tasks
        self.robot_types = robot_types
        self.tasks = []
        self.obs_type = obs_type
        self.envs = []
        self.current_env = None
        self.eval = False
        force_phys_steps = physics_steps is not None
        self.base_env_params = {
            'phys_steps': physics_steps,
            'settle_steps': settle_steps,
            'force_phys_steps': force_phys_steps,
            'obs_type': obs_type,
            'add_semantics': add_semantics,
            'rotation_representation': rotation_representation,
            'res_hw': LOW_RES if res == 'low' else DEFAULT_RES,
            'dense_reward': dense_reward,
        }
        self.render_mode = 'rgb_array'
        self.base_env = BaseEnv(**self.base_env_params)
        self.add_semantics = add_semantics
        self.rotation_representation = rotation_representation
        # for image observation the state dimension depends on the resolution
        # otherwise it reports the entity state dimension
        if obs_type == 'state':
            self.state_dim = 3 # 3 xyz
            if rotation_representation == 'matrix':
                self.state_dim += 9
            elif rotation_representation == 'quaternion':
                self.state_dim += 4
            self.state_dim += 2 # size (h,w)
            self.state_dim += 16 if add_semantics else 0
            # define the observation space as a sequence of states
            self.observation_space = gym.spaces.Sequence(
                gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float64),
                stack = True,
            )
        else:
            self.state_dim = (*self.base_env.res_hw, 3) # RGB image
            # define the observation space as an image
            self.observation_space = gym.spaces.Box(low=0, high=255, shape=self.state_dim, dtype=np.uint8)
        # extend the observation space with the task and robot embeddings
        self.task_emb_dim = 8
        self.robot_emb_dim = 8
        self.qpos_dim = 30
        self.qvel_dim = 30
        self.observation_space = gym.spaces.Dict({
            'observation': self.observation_space,
            'task_embedding': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.task_emb_dim,), dtype=np.float64),
            'robot_embedding': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.robot_emb_dim,), dtype=np.float64),
            'qpos': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.qpos_dim,), dtype=np.float64),
            'qvel': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.qvel_dim,), dtype=np.float64),
        })
        # define the action space
        self.max_action_dim = 30
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(self.max_action_dim,), dtype=np.float64)
        self.setup_tasks(self.task_names)

    def setup_tasks(self, task_names):
        self.tasks = {}
        for task_name in task_names:
            episode_length = ENV_CONFIGS[task_name]['episode_length']
            task = eval(task_name)(max_episode_steps=episode_length, rand_dynamics= False)
            self.tasks[task_name] = task
    
    def update(self, task_names, robot_types):
        self.task_names = task_names
        self.robot_types = robot_types
        self.setup_tasks(task_names)
    
    def reset(self, seed = None, options=None):
        super().reset(seed=seed, options=options)
        if options is None:
            task_name = random.choice(self.task_names)
            self.task = self.tasks[task_name]
            self.robot_type = random.choice(self.robot_types)
            self.task.set_variant({})
            self.task.reset_poses = None
        else:
            task_name = options['task_name']
            self.task = self.tasks[task_name]
            self.robot_type = options['robot_type']
            # `jitter_scale` scales every jitter bound; absent or 1.0 = nominal variant.
            variant_config = options['variant_config']
            scale = variant_config.get('jitter_scale')
            if scale is not None and float(scale) == 0.0:
                # scale 0 IS Demo: zeroing the bounds is not enough (randomisers still
                # resample within a zero-width window), so switch the flags off outright.
                # Semantic randomisation (colours/shapes/count) is a different axis, left alone.
                variant_config = dict(variant_config)
                for flag in ('rand_layout_minor', 'rand_layout_full', 'real_reset_jitter'):
                    variant_config[flag] = False
            self.task.set_variant(variant_config)
            self.task.reset_poses = options.get('reset_poses')
            # Applied AFTER set_variant and BEFORE base_env.reset(), which is where
            # generate_entities reads the bounds.
            self.task.jitter_pct = type(self.task).JITTER_PCT * (
                1.0 if scale is None else float(scale))
        if seed is not None:
            # Re-seed the TASK prng, not just gymnasium's self.np_random: layout
            # randomisation reads task.rng, which is otherwise seeded once at
            # construction, so a caller could not reproduce a layout.
            self.task.seed(seed)
        self.base_env.register_task(self.task, self.robot_type)
        return self.base_env.reset()
    
    def step(self, action):
        return self.base_env.step(action)

    def render(self):
        return self.base_env.render(camera_name='film')

    def close_extras(self, **kwargs):
        self.base_env.close()
