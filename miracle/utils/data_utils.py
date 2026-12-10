import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Dict, List, Tuple
from .semantic_embedding import SemanticEmbedding

def create_M_pinv(T):
    """
    Create a T x T tridiagonal matrix M where:
    - The first row is zeros.
    - For rows 1 to T-1, the diagonal is 2 and the off-diagonals are -1.
    This M acts as a discrete Laplacian (ignoring the first row) so that its
    pseudo-inverse will produce smooth perturbations.
    """
    M = torch.zeros((T, T))
    # We leave the first row as zeros.
    for i in range(1, T):
        M[i, i] = 2.0
        if i - 1 >= 1:
            M[i, i - 1] = -1.0
        if i + 1 < T:
            M[i, i + 1] = -1.0
    M_pinv = torch.linalg.pinv(M)
    return M_pinv

class MiracleDataset(Dataset):
    def __init__(self, data: Dict[str, List], add_semantics: bool = True, 
                 rotation_representation: str = 'matrix', num_transitions: int = 1):
        """Dataset class for MIRACLE demonstrations.
        Returns tuples of (current_obs, next_obs, task_embed).
        """
        super().__init__()
        self.add_semantics = add_semantics
        self.rotation_representation = rotation_representation
        self.sequence_length = num_transitions + 1
        self.task_embeddings = {
            idx : np.array(SemanticEmbedding.get_task_embed(name))
            for idx, name in enumerate(data.keys())
        }
        self.task_name_map = {idx: name for idx, name in enumerate(data.keys())}
        # task start idx given that all the trajectories are of the same length
        task_samples = [0] + [len(task)*len(task[0]) for task in data.values()]
        self.task_start_idx = np.cumsum(task_samples)
        self.traj_length = [len(task[0]) for task in data.values()]
        self.data = data
        self.M_pinv = create_M_pinv(20)

    def global_to_local_idx(self, idx):
        """A function to convert global to local idx
            The global idx is the index in the concatenated list of all samples
            The idx is converted to get task name, traj idx and local idx
        """
        task = np.searchsorted(self.task_start_idx, idx, side='right') - 1
        traj_idx = (idx - self.task_start_idx[task]) // self.traj_length[task]
        local_idx = (idx - self.task_start_idx[task]) % (self.traj_length[task])
        return task, traj_idx, local_idx

    def __len__(self):
        return self.task_start_idx[-1]

    def __getitem__(self, idx):
        """Return tuple of (current_obs, next_obs, task_embed) as NumPy arrays."""
        task, traj_idx, local_idx = self.global_to_local_idx(idx)
        task_name = self.task_name_map[task]
        local_indices = np.maximum(np.arange(local_idx-self.sequence_length, local_idx), 0)
        obs = [self.data[task_name][traj_idx][i] for i in local_indices]
        task_embed = self.task_embeddings[task]
        obs = self.process_obs(obs)
        # change the sign of the x and y coordinates to match the mujoco convention
        obs[..., :2] *= -1
        return obs, task_embed
    
    def noising(self, x_traj, signal_factor):
        N, L, E, D = x_traj.shape
        # sample noise same shape as x_target
        noise = np.random.randn(N, 20, E, D)
        # propagate the noise smoothly along the trajectory using the M_pinv
        disturbance = np.einsum('ij,njcd->nicd', self.M_pinv, noise)
        disturbance = disturbance[:, :x_traj.shape[1]]
        return signal_factor * x_traj + (1-signal_factor) * disturbance
    
    def sample_traj(self, create_sequence = False, target_prediction_horizon = 1, signal_ratio = 0.98):
        idx = np.random.randint(self.task_start_idx[-1])
        task, traj_idx, local_idx = self.global_to_local_idx(idx)
        task_name = self.task_name_map[task]
        traj = self.data[task_name][traj_idx]
        traj = self.process_obs(traj)
        trajs = [traj]
        for i in range(1, target_prediction_horizon+1):
            trajs.append(np.concatenate([traj[i:], trajs[-1][-i:]], axis=0))
        trajs.pop(0)
        target_traj = np.stack(trajs, axis=1)
        if create_sequence:
            trajs = [traj]
            for i in range(1, self.sequence_length):
                trajs.append(np.concatenate([trajs[-1][:i], traj[:-i]], axis=0))
            traj = np.stack(trajs[::-1], axis=1)
            traj = self.noising(traj, signal_ratio)
        task_embed = self.task_embeddings[task][None, :].repeat(traj.shape[0], axis=0)
        return np.asarray(traj), np.asarray(task_embed), np.asarray(target_traj)
    
    def matrix_to_mujoco_quaternion(self, matrix):
        """Convert a rotation matrix to a mujoco quaternion."""
        qw = np.sqrt(1 + matrix[..., 0, 0] + matrix[..., 1, 1] + matrix[..., 2, 2]) / 2
        qx = (matrix[..., 2, 1] - matrix[..., 1, 2]) / (4 * qw)
        qy = (matrix[..., 0, 2] - matrix[..., 2, 0]) / (4 * qw)
        qz = (matrix[..., 1, 0] - matrix[..., 0, 1]) / (4 * qw)
        # MuJoCo Quaternion convention (w,x,y,z)
        return np.array([qw, qx, qy, qz]).transpose(1, 2, 0)

    def process_obs(self, obs):
        # strip the keys from the values of all dict
        if self.add_semantics:
            obs = [[np.concatenate([np.array(v), SemanticEmbedding.get_embedding(k)]) for k, v in d_obs.items()] for d_obs in obs]
        else:
            obs = [v for d_obs in obs for k, v in d_obs.items()]
        obs = np.array(obs)
        if self.rotation_representation == 'quaternion':
            xyz, R, rest = obs[..., :3], obs[..., 3:12], obs[..., 12:]
            R = R.reshape(R.shape[:-1] + (3, 3))
            Q = self.matrix_to_mujoco_quaternion(R)
            obs = np.concatenate([xyz, Q, rest], axis=-1).round(3)
        return np.array(obs)

    @staticmethod
    def collate_fn(batch):
        obs_sequences, task_embeds = zip(*batch)
        task_embeds = np.stack(task_embeds, axis=0)
        try:
            obs_sequences = np.stack(obs_sequences, axis=0)
        except:
            lengths = np.array([obs.shape[1] for obs in obs_sequences])
            max_length = lengths.max()
            obs_sequences = np.stack([
                np.pad(obs, ((0, 0), (0, max_length - length), (0, 0)))
                for obs, length in zip(obs_sequences, lengths)
            ])
        return np.asarray(obs_sequences), np.asarray(task_embeds)