"""
data.py

1. Imports the MNIST dataset
2. Converts MATLAB data into NumPy vectors
3. Normalizes the data from [0, 255] to [0, 1] ranges
4. Exports processed data

Credit: Evan Chou, ECE 174 FA26
"""

import numpy as np

def import_dataset(file_name: str) -> np.array:
    """
    Uses SciPy library to read the mnist.mat file, in the same directory.
    Also automatically converts MATLAB data into NumPy arrays.

    Parameter: Name of .mat file in the same directory as Jupyter notebook where function is called.
    """
    import scipy.io
    A = scipy.io.loadmat(file_name)
    return A

def normalize(array: np.array) -> np.array:
    """
    Normalizes data values from [0, 255] to [0,1] ranges using Min-Max Normalization formula
    
    Parameter: NumPy array of [n samples, 784]
    """
    A_flattened = array.flatten() # Flattens array to one vector
    A_normalized = (A_flattened - A_flattened.min()) / (A_flattened.max() - A_flattened.min()) # Min-Max normalize
    return A_normalized.reshape(array.shape) # Return array with original shape but normalized values

def add_bounded_noise(X: np.ndarray, epsilon: float, seed: int = None) -> np.ndarray:
    """
    Adds a noise vector n_i to every image x_i such that ||n_i||_2 <= epsilon.
    Each n_i points in a uniformly random direction and has norm exactly epsilon (the worst case of the bound).

    Parameters: NumPy array of [n samples, 784], noise level epsilon, random seed
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(X.shape) # Random Gaussian directions
    noise = noise / np.linalg.norm(noise, axis=1, keepdims=True) # Make every row a unit vector
    return X + epsilon * noise # Scale each row to norm epsilon and add to the images
