"""
metrics.py

Declares error rate anad confusion matrix functions using given y_pred and y_actual NumPy arrays

Credit: Evan Chou, ECE 174 FA26
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def error(y_pred: np.ndarray, y_actual: np.ndarray) -> int:
    """Number of misclassified samples (count of y_pred != y_actual)."""
    y_pred = np.asarray(y_pred).reshape(-1)
    y_actual = np.asarray(y_actual).reshape(-1)
    return int(np.sum(y_pred != y_actual))

def error_rate(y_pred: np.ndarray, y_actual: np.ndarray) -> float:
    """Fraction of misclassified samples (error count / total samples)."""
    return error(y_pred, y_actual) / np.asarray(y_actual).size

def confusion_matrix(y_pred: np.ndarray, y_actual: np.ndarray) -> None:
    y_actual = y_actual.reshape(-1)
    y_pred = y_pred.reshape(-1)

    classes = np.unique(y_actual)

    matrix = np.zeros((len(classes), len(classes)), dtype=int)

    class_to_index = {label: i for i, label in enumerate(classes)}

    for actual, predicted in zip(y_actual, y_pred):
        matrix[class_to_index[actual], class_to_index[predicted]] += 1

    plt.figure(figsize=(10,8))
    sns.heatmap(
        matrix,
        annot=True,
        xticklabels=classes,
        yticklabels=classes
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("Confusion Matrix")
    plt.show()