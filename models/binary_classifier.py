"""
binary_classifier.py

1. Declares a Binary Classifier object class with weights and is_trained parameters
2. Solves Ax = B using Gaussian elimination
3. Trains the model and saves its weights using the normal equation
4. Predicts unseen data using the saved weights
5. Tests and computes the accuracies of the binary classifier model

Credit: Evan Chou, ECE 174 FA26
"""

from typing import Callable, Optional
import numpy as np
from activation_functions import identity

class Binary_Classifier:
    def __init__(self):
        self.weights = None
        self.activation = identity
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray, activation: Optional[Callable] = None) -> None:
        """
        Training and saving the weights of the model after solving.

        activation: function from utils/activation_functions.py applied element-wise to the features before fitting (defaults to identity).
        """

        # Default to identity, and save the activation so predict() reuses the same one
        self.activation = activation if activation is not None else identity
        X = self.activation(X)

        # Stacking a column of 1s onto the 60k x 784 matrix = 60k x 785 matrix
        X_bar = np.column_stack((X, np.ones(X.shape[0])))
        y = y.reshape(-1).astype(float) # Flatten y into a 1D array/vector

        # Normal Equation: (X.T @ X)w = X.T @ y
        A = X_bar.T @ X_bar
        b = X_bar.T @ y

        self.weights = np.linalg.pinv(X_bar) @ y # w = X^+ @ y 
        self.is_trained = True

    def train_from_pinv(self, X_bar_pinv: np.ndarray, y: np.ndarray, activation: Optional[Callable] = None) -> None:
        """
        Same as train(), but reuses an already computed pseudoinverse of X_bar (features with the column of 1s).
        Used by the One vs. All classifier, where all 10 classifiers share the same X_bar and only y changes.
        """
        self.activation = activation if activation is not None else identity
        y = y.reshape(-1).astype(float) # Flatten y into a 1D array/vector

        self.weights = X_bar_pinv @ y # w = X^+ @ y
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Classifier not trained yet.")
        
        # Apply the same activation used during training
        X = self.activation(X)

        # Stack column of 1s onto the 10k x 784 matrix = 10k x 785 matrix 
        X_bar = np.column_stack((X, np.ones(X.shape[0]))) 

        # Predict and return scores of test data using trained weights
        scores = X_bar @ self.weights
        return scores

    def test(self, X: np.ndarray, y: np.ndarray):
        predictions = (self.predict(X) >= 0.5).astype(int) # Predict and round values to 0s and 1s (False and Trues)
        y = y.reshape(-1) # Flatten true labels to 1D vector array

        return np.mean(predictions == y) # Returns average accuracy of the predictions