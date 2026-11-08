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
