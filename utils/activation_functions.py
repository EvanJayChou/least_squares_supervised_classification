"""
activation_functions.py

Declares multiple nonlinear mappings and functions for feature maps.

Credit: Evan Chou, ECE 174 FA26
"""

import numpy as np

def identity(x: np.ndarray) -> np.ndarray:
    return x

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))

def sinusoidal(x: np.ndarray) -> np.ndarray:
    return np.sin(x)

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)