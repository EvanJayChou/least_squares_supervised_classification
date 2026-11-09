"""
feature_mapping.py

1. Declares a Random Feature Map object class with random weights W, biases b, and a non-linearity g(.)
2. Maps each input image x (784 pixels) to an L-dimensional feature vector h(x) = g(Wx + b)
3. Is callable, so it can be passed as the "activation" argument of every classifier in models/

Credit: Evan Chou, ECE 174 FA26
"""

from typing import Callable, Optional
import numpy as np
from activation_functions import identity

class Random_Feature_Map:
    def __init__(self, L: int, input_dim: int = 784, activation: Optional[Callable] = None, seed: Optional[int] = None):
        """
        L: number of features (rows of W)
        input_dim: number of pixels per image (columns of W)
        activation: non-linearity g(.) from utils/activation_functions.py (defaults to identity)
        seed: random seed so the same W and b can be regenerated
        """
        self.L = L
        self.activation = activation if activation is not None else identity

        # W is L x 784 and b is L x 1, both with i.i.d. N(0, 1) entries
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((L, input_dim))
        self.b = rng.standard_normal(L)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """
        X: [n samples, 784] -> returns [n samples, L]
        Each row x becomes g(Wx + b), so for the whole matrix: g(X @ W.T + b)
        """
        return self.activation(X @ self.W.T + self.b)
