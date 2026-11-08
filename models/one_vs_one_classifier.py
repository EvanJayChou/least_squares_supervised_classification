"""
one_vs_one_classifier.py

1. Declares a One vs. One Classifier object class with a dictionary of binary classifiers.
2. Trains each individual binary classifier for each pair of classes.

Credit: Evan Chou, ECE 174 FA26
"""

import numpy as np
from binary_classifier import Binary_Classifier

class One_Vs_One_Classifier:
    def __init__(self):
        self.classifiers = {} # Will only have K(K-1)/2 binary classifiers

    def train(self, X, y):
        pass

    def predict(self, X):
        pass

    def test(self, X: np.array, y: np.array) -> float:
        predictions = self.predict(X)
        y = y.reshape(-1)

        return np.mean(predictions == y)