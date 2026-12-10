from .base import BaseEnvironment
import gymnasium as gym
import numpy as np
from .utils import DatasetFromList
from miracle import ENV_CONFIGS
import os
import imageio
    
class MiracleVectorWrapper(gym.vector.VectorObservationWrapper):
    def observations(self, obs):
        """Standardize vectorized observation format."""
        frames = obs['observation']
        if hasattr(frames[0], 'shape'):
            n_envs = len(frames)
            shapes = np.array([frames[i].shape for i in range(n_envs)])
            E, D = max(shapes[:, 0]), shapes[0, 1]
            padded = np.zeros((n_envs, 1, E, D), dtype=np.float32)
            for i in range(n_envs):
                E = frames[i].shape[0]
                padded[i, 0, :E] = frames[i]
            obs['observation'] = padded
            obs['task_embedding'] = np.array(obs['task_embedding'])
            obs['robot_embedding'] = np.array(obs['robot_embedding'])
            obs['qpos'] = np.array(obs['qpos'])
            obs['qvel'] = np.array(obs['qvel'])
        else:
            n_frames = len(frames)
            n_envs = len(frames[0])
            shapes = np.array([frames[i][j].shape for i in range(n_frames) for j in range(n_envs)])
            E, D = max(shapes[:, 0]), shapes[0, 1]
            padded = np.zeros((n_envs, n_frames, E, D), dtype=np.float32)
            for i in range(n_frames):
                for j in range(n_envs):
                    E = frames[i][j].shape[0]
                    padded[j, i, :E] = frames[i][j]
            obs['observation'] = padded
            obs['task_embedding'] = np.array([task_emb[-1] for task_emb in obs['task_embedding']])
            obs['robot_embedding'] = np.array([robot_emb[-1] for robot_emb in obs['robot_embedding']])
            obs['qpos'] = np.array(obs['qpos'][:,-1])
            obs['qvel'] = np.array(obs['qvel'][:, -1])
        return obs 
    
class MiracleEnv(BaseEnvironment):
    """ Miracle Environment Wrapper"""
    def __init__(self, num_envs=6, frame_stack=4, **kwargs):
        self.add_semantics = kwargs.get('add_semantics', True)
        self.rotation_representation = kwargs.get('rotation_representation', 'quaternion')
        self.tasks = kwargs.get('tasks', [])
        self.robots = kwargs.get('robot_types', [])
        self.env_kwargs = kwargs.copy()
        super().__init__(num_envs=num_envs, frame_stack=frame_stack, **kwargs)
    
    def _get_env_spec(self):
        """Get environment specification."""
        return gym.spec('Miracle-v0')

    def _get_vec_wrappers(self):
        """Create vectorized environment wrapper."""
        return [MiracleVectorWrapper]
    
    def create_dataset(self, num_transitions = 4):
        """Create a dataset from the environment."""
        temp_env = gym.make('Miracle-v0', **self.env_kwargs)
        observations = []
        task_embs = []
        for task_name, task in temp_env.unwrapped.tasks.items():
            obs, task_emb = task.load_demos(rotation_representation=self.rotation_representation, add_semantics=self.add_semantics)
            observations.extend(obs)
            task_embs.extend(task_emb)
        self.dataset = DatasetFromList(observations, task_embs, num_transitions)
        return self.dataset
    
    def evaluate(self, policy, num_evaluations=10, variants = ['Demo']):
        results = {}
        for robot_type in self.robots:
            results[robot_type] = {}
            for task_name in self.tasks:
                results[robot_type][task_name] = {}
                task_configs = ENV_CONFIGS[task_name]['variants']
                variants = task_configs.keys() if variants == 'all' else variants
                for variant in variants:
                    variant_config = task_configs[variant]
                    options = {
                        'task_name': task_name,
                        'robot_type': robot_type,
                        'variant_config': variant_config
                    }
                    print(f"Evaluating {robot_type} on {task_name} with {variant}")
                    scores = self.rollout(policy, num_evaluations, options=options)
                    results[robot_type][task_name][variant] = np.array(scores).mean()
        return results
    
    def record_videos(self, policy, num_episodes: int = 1, save_dir: str = "videos", label: str = "video", variants=['Demo']):
        """Record videos of policy performance."""
        os.makedirs(save_dir, exist_ok=True)
        video_paths = []
        for robot_type in self.robots:
            for task_name in self.tasks:
                task_configs = ENV_CONFIGS[task_name]['variants']
                variants = task_configs.keys() if variants == 'all' else variants
                for variant in variants:
                    variant_config = task_configs[variant]
                    options = {
                        'task_name': task_name,
                        'robot_type': robot_type,
                        'variant_config': variant_config
                    }
                    _, frames = self.rollout(policy, num_evaluations=num_episodes, return_frames=True, max_steps=200, options=options)
                    if frames:
                        folder_name = os.path.join(save_dir, f"{robot_type}/{task_name}/{variant}")
                        os.makedirs(folder_name, exist_ok=True)
                        video_path = os.path.join(folder_name, f"{label}.mp4")
                        print(video_path)
                        imageio.mimsave(video_path, frames, fps=15)
                        video_paths.append(video_path)
        return video_paths