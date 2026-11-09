"""
one_vs_all_classifier.py

1. Declares a One vs. One Classifier object class with a dictionary of binary classifiers.
2. Trains each individual binary classifier for each class.
3. Predicts the image class probabilities and returns highest probable classification.

Credit: Evan Chou, ECE 174 FA26
"""

from typing import Callable, Optional
import numpy as np
from binary_classifier import Binary_Classifier

class One_Vs_All_Classifier:
    def __init__(self):
        self.classifiers = {}
        self.classes = None
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray, activation: Optional[Callable] = None) -> None:
        """
        activation: function from utils/activation_functions.py passed to every binary classifier (defaults to identity when None).
        """
        self.classes = np.unique(y) # Takes all the unique classes/labels in the dataset
        y = y.reshape(-1) # Flatten y into a 1D array/vector

        # Every binary classifier sees the same X, so compute the features and the pseudoinverse only once
        # (otherwise the same 60k x (L+1) pseudoinverse would be recomputed 10 times)
        X_features = activation(X) if activation is not None else X
        X_bar = np.column_stack((X_features, np.ones(X_features.shape[0])))
        X_bar_pinv = np.linalg.pinv(X_bar)

        # Iterate and train classifiers for each unique label
        for label in self.classes:
            y_labels = np.where(y == label, 1.0, -1.0) # For each label, create new y array where the images that have the current iterated label is 1, and -1 everywhere else.
            model = Binary_Classifier()
            model.train_from_pinv(X_bar_pinv, y_labels, activation) # Train binary classifier on the current iterated label
            self.classifiers[label] = model # Add trained classifier into the dictionary of all unique label classifiers

        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Classifier not trained yet.")
        
        # All classifiers share the same activation/feature map, so compute the features only once
        activation = next(iter(self.classifiers.values())).activation
        X_features = activation(X)
        X_bar = np.column_stack((X_features, np.ones(X_features.shape[0])))

        scores = [] # Store scores for all classifiers on the input data

        # Iterate through every label and classifier in the model
        for label, model in self.classifiers.items():
            scores.append(X_bar @ model.weights) # Predict scores for different classifiers

        scores = np.array(scores) # Convert to NumPy array

        predictions = np.argmax(scores, axis=0) # Find classifier with highest score for each image

        return self.classes[predictions] # Return mapped predictions to class/label
    
    def test(self, X: np.ndarray, y: np.ndarray) -> float:
        predictions = self.predict(X)
        y = y.reshape(-1)

        return np.mean(predictions == y)