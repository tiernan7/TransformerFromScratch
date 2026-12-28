import numpy as np

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the Mean Absolute Error (MAE) between true and predicted values.

    Args:
        y_true (np.ndarray): True values.
        y_pred (np.ndarray): Predicted values.aree 

    Returns:
        float: The mean absolute error.
    """
    return np.mean(np.abs(y_true - y_pred))

def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the Binary Cross-Entropy loss between true and predicted values.

    Args:
        y_true (np.ndarray): True binary labels (0 or 1).
        y_pred (np.ndarray): Predicted probabilities (between 0 and 1).

    Returns:
        float: The binary cross-entropy loss.
    """
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def categorical_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the Categorical Cross-Entropy loss between true and predicted values.

    Args:
        y_true (np.ndarray): True one-hot encoded labels.
        y_pred (np.ndarray): Predicted probabilities for each class.

    Returns:
        float: The categorical cross-entropy loss.
    """
    # Clip predictions to avoid log(0)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))