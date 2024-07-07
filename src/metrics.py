import numpy as np


def accuracy_score(y_true, y_pred):
    """
    Computes the accuracy score.

    Parameters:
    y_true (np.ndarray): True labels.
    y_pred (np.ndarray): Predicted labels.

    Returns:
    float: Accuracy score as a float.
    """
    assert len(y_true) == len(y_pred), "The length of true labels and predicted labels must be the same."
    correct_predictions = np.sum(y_true == y_pred)
    total_predictions = len(y_true)
    return correct_predictions / total_predictions
