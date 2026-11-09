"""
one_vs_one_classifier.py

1. Declares a One vs. One Classifier object class with a dictionary of binary classifiers.
2. Trains each individual binary classifier for each pair of classes.
3. Accumulates votes for each predicted sample.
4. Returns class label with the most votes.

Credit: Evan Chou, ECE 174 FA26
"""

from itertools import combinations
from typing import Callable, Optional
import numpy as np
from binary_classifier import Binary_Classifier

class One_Vs_One_Classifier:
    def __init__(self):
        self.classifiers = {} # Will only have K(K-1)/2 binary classifiers
        self.classes = []
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray, activation: Optional[Callable] = None) -> None:
        """
        activation: function from utils/activation_functions.py passed to every
                    binary classifier (defaults to identity when None).
        """
        self.classes = np.unique(y)
        y = y.reshape(-1)
        pairs = combinations(self.classes, 2)

        for class_A, class_B in pairs:
            current_set = np.isin(y, [class_A, class_B])
            X_filtered = X[current_set]
            y_filtered = y[current_set]
            y_filtered = (y_filtered == class_B).astype(int)

            model = Binary_Classifier()
            model.train(X_filtered, y_filtered, activation)
            self.classifiers[(class_A, class_B)] = model

        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            return ValueError("Classifier not trained yet.")

        # Initialize votes for all samples based on the number of classes
        votes = np.zeros((X.shape[0], len(self.classes)), dtype=int)

        # Iterate through every binary classifier pair
        for (class_A, class_B), model in self.classifiers.items():
            predictions = model.predict(X)

            votes[:, np.where(self.classes == class_A)[0][0]] += (predictions < 0.5)
            votes[:, np.where(self.classes == class_B)[0][0]] += (predictions >= 0.5)

        predictions = np.argmax(votes, axis=1)
        return self.classes[predictions]

    def test(self, X: np.ndarray, y: np.ndarray) -> float:
        predictions = self.predict(X)
        y = y.reshape(-1)

        return np.mean(predictions == y)