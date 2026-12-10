import numpy as np
import os
import pickle
from miracle.entities.utils import ShapeType, ShapeColour
from miracle.tasks import get_available_tasks

def create_orthogonal_embeddings(num_classes, feature_dim):
    """Create orthogonal embeddings using SVD.
    Args:
        num_classes (int): Number of classes that need embeddings
        feature_dim (int): Dimension of each embedding vector
    Returns:
        numpy.ndarray: Array of shape (num_classes, feature_dim) containing orthogonal embeddings
    """
    # Create a random matrix with dimensions that guarantee enough orthogonal vectors
    random_matrix = np.random.randn(max(num_classes, feature_dim), max(num_classes, feature_dim))
    U, _, _ = np.linalg.svd(random_matrix, full_matrices=True)
    # Take the first num_classes rows and feature_dim columns
    embeddings = U[:num_classes, :feature_dim]
    # Normalize the embeddings
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings

def generate_embeddings():
    # List all types that need embeddings
    shape_types = ['robot', 'goal'] + [t.value for t in ShapeType]
    color_types = ['none'] + [c.value for c in ShapeColour]
    task_names = get_available_tasks()
    robot_types = ['discrete', 'continuous', 'panda', 'xarm7', 'car', 'pointmass']
    
    FEATURE_DIM = 8

    # Generate embeddings
    shape_emb = create_orthogonal_embeddings(len(shape_types), FEATURE_DIM)
    color_emb = create_orthogonal_embeddings(len(color_types), FEATURE_DIM)
    task_emb = create_orthogonal_embeddings(len(task_names), FEATURE_DIM)
    robot_emb = create_orthogonal_embeddings(len(robot_types), FEATURE_DIM)

    # Create direct mapping dictionaries
    shape_embeddings = {shape_type: emb for shape_type, emb in zip(shape_types, shape_emb)}
    color_embeddings = {color_type: emb for color_type, emb in zip(color_types, color_emb)}
    task_embeddings = {task_name: emb for task_name, emb in zip(task_names, task_emb)}
    robot_embeddings = {robot_type: emb for robot_type, emb in zip(robot_types, robot_emb)}

    embedding_data = {
        'shape_embeddings': shape_embeddings,
        'color_embeddings': color_embeddings,
        'task_embeddings': task_embeddings,
        'robot_embeddings': robot_embeddings
    }

    # Save embeddings
    save_path = os.path.join(os.path.dirname(__file__), 'fixed_embeddings.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(embedding_data, f)

if __name__ == "__main__":
    generate_embeddings()
