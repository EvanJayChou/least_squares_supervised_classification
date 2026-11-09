import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def error_rate(y_pred: np.ndarray, y_actual: np.ndarray) -> float:
    return np.mean(y_pred != y_actual)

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