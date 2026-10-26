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
    """
    import scipy.io
    A = scipy.io.loadmat(file_name)
    return A

def normalize(array: np.array) -> np.array:
    """
    Normalizes data values from [0, 255] to [0,1] ranges
    """
    pass

if __name__ == "__main__":
    FILE_NAME = "mnist.mat"
    A = import_dataset(FILE_NAME)
    A_normalized = normalize(A)
    np.save("normalized_mnist", A) # Saves normalized data as a .npy file