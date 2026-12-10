import numpy as np
import os
import pickle

class SemanticEmbedding:
    _instance = None
    _embedding_data = None
    _embedding_file = os.path.join(os.path.dirname(__file__), 'fixed_embeddings.pkl')

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(SemanticEmbedding, cls).__new__(cls)
            cls._load_embeddings()
        return cls._instance

    @classmethod
    def _load_embeddings(cls):
        if not os.path.exists(cls._embedding_file):
            from .generate_embeddings import generate_embeddings
            generate_embeddings()
        
        with open(cls._embedding_file, 'rb') as f:
            cls._embedding_data = pickle.load(f)

    @classmethod
    def get_embedding(cls, entity_name):
        """Get combined embedding for an entity."""
        if cls._embedding_data is None:
            cls._load_embeddings()

        parts = entity_name.split('_')
        # remove the last part if it is a number
        if parts[-1].isdigit():
            parts = parts[:-1]
        shape_type = parts[0]
        color_name = parts[1] if len(parts) > 1 else 'none'
        
        shape_embedding = cls._embedding_data['shape_embeddings'][shape_type]
        color_embedding = cls._embedding_data['color_embeddings'][color_name]
        
        return np.concatenate([shape_embedding, color_embedding])
    
    @classmethod
    def get_task_embed(cls, task_name):
        """Get embedding for a task."""
        if cls._embedding_data is None:
            cls._load_embeddings()
        if task_name not in cls._embedding_data['task_embeddings']:
            return np.zeros(8)
        return cls._embedding_data['task_embeddings'][task_name]
    
    @classmethod
    def get_robot_embed(cls, robot_name):
        """Get embedding for a robot."""
        if cls._embedding_data is None:
            cls._load_embeddings()
        if robot_name not in cls._embedding_data['robot_embeddings']:
            return np.zeros(8)
        return cls._embedding_data['robot_embeddings'][robot_name]
