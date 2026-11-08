import numpy as np

def accuracy(y_test: np.array, y_predict: np.array):
    y_test = y_test.reshape(-1)
    return np.mean(y_predict == y_test)

def error():
    pass

def error_rate():
    pass

def confusion_matrix():
    pass