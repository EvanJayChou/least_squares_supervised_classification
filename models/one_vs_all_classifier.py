"""
one_vs_all_classifier.py

1. Declares a One vs. One Classifier object class with a dictionary of binary classifiers.
2. Trains each individual binary classifier for each class.
3. Predicts the image class probabilities and returns highest probable classification.

Credit: Evan Chou, ECE 174 FA26
"""

import numpy as np
from binary_classifier import Binary_Classifier

class One_Vs_All_Classifier:
    def __init__(self):
        self.classifiers = {}
        self.classes = None
        self.is_trained = False

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        self.classes = np.unique(y) # Takes all the unique classes/labels in the dataset
        y = y.reshape(-1) # Flatten y into a 1D array/vector

        # Iterate and train classifiers for each unique label
        for label in self.classes:
            y_labels = np.where(y == label, 1.0, -1.0) # For each label, create new y array where the images that have the current iterated label is 1, and -1 everywhere else.
            model = Binary_Classifier()
            model.train(X, y_labels) # Train binary classifier on the current iterated label 
            self.classifiers[label] = model # Add trained classifier into the dictionary of all unique label classifiers

        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Classifier not trained yet.")
        
        scores = [] # Store scores for all classifiers on the input data

        # Iterate through every label and classifier in the model
        for label, model in self.classifiers.items():
            scores.append(model.predict(X)) # Predict scores for different classifiers

        scores = np.array(scores) # Convert to NumPy array

        predictions = np.argmax(scores, axis=0) # Find classifier with highest score for each image

        return self.classes[predictions] # Return mapped predictions to class/label
    
    def test(self, X: np.ndarray, y: np.ndarray):
        predictions = self.predict(X) # Pre
        y = y.reshape(-1)

        return np.mean(predictions == y)