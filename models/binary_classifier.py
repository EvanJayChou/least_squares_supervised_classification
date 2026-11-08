"""
binary_classifier.py

1. Declares a Binary Classifier object class with weights and is_trained parameters
2. Solves Ax = B using Gaussian elimination
3. Trains the model and saves its weights using the normal equation
4. Predicts unseen data using the saved weights
5. Tests and computes the accuracies of the binary classifier model

Credit: Evan Chou, ECE 174 FA26
"""

import numpy as np

class Binary_Classifier:
    def __init__(self):
        self.weights = None
        self.is_trained = False

    # NOTE: Unused function from 1st code iteration - Use pseudoinverse now
    def _solve(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Solving Ax = B using Gaussian elimination by partial pivoting.
            Source: MIT
        """
        n = len(b) # Number of equations/unknowns
        augmented_matrix = np.column_stack((A, b))

        # Forward Elimination
        for i in range(n):
            pivot = i + np.argmax(np.abs(augmented_matrix[i:, i])) # Find the largest absolute value in the 1st column during each loop
            augmented_matrix[[i, pivot]] = augmented_matrix[[pivot, i]] # Swap the rows

            # Check pivot before proceeding
            if np.isclose(augmented_matrix[i,i], 0):
                raise ValueError(f"Zero pivot at column {i}")

            # Eliminating/subtracting values under the pivot
            for j in range(i + 1, n):
                factor = augmented_matrix[j, i] / augmented_matrix[i, i] 
                augmented_matrix[j, i:] -= factor * augmented_matrix[i, i:] 

        # Back substitution
        x = np.zeros(n) # Initialize x vector

        # Solving for the x vector values
        for i in range(n - 1, -1, -1):
            x[i] = (augmented_matrix[i, -1] - augmented_matrix[i, i+1:n] @ x[i+1:n]) / augmented_matrix[i,i]

        return x

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Training and saving the weights of the model after solving.
        """
        # Stacking a column of 1s onto the 60k x 784 matrix = 60k x 785 matrix
        X_bar = np.column_stack((X, np.ones(X.shape[0])))
        y = y.reshape(-1).astype(float) # Flatten y into a 1D array/vector

        # Normal Equation: (X.T @ X)w = X.T @ y
        A = X_bar.T @ X_bar
        b = X_bar.T @ y

        # self.weights = self._solve(A, b) Commented out because of the ValueError, so proceed to use pseudoinverse
        self.weights = np.linalg.pinv(X_bar) @ y # w = X^+ @ y 
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Classifier not trained yet.")
        
        # Stack column of 1s onto the 10k x 784 matrix = 10k x 785 matrix 
        X_bar = np.column_stack((X, np.ones(X.shape[0]))) 

        # Predict and return scores of test data using trained weights
        scores = X_bar @ self.weights
        return scores

    def test(self, X: np.ndarray, y: np.ndarray):
        predictions = (self.predict(X) >= 0.5).astype(int) # Predict and round values to 0s and 1s (False and Trues)
        y = y.reshape(-1) # Flatten true labels to 1D vector array

        return np.mean(predictions == y) # Returns average accuracy of the predictions