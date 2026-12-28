import numpy as np

def random_normal(n_rows, n_cols, rng):
    """
    Generate a random matrix with a normal distribution.
    Parameters:
        n_rows : int
            Number of rows in the output matrix.
        n_cols : int
            Number of columns in the output matrix.
        rng : np.random.Generator
            A random number generator instance.
    Returns:
        np.ndarray
            A matrix of shape (n_rows, n_cols) with normally distributed random values.
    """
    return rng.normal(0, 1, (n_rows, n_cols))

def xavier_uniform(n_rows, n_cols, rng):
    """
    Generate a random matrix with Xavier uniform initialization.
        Parameters:
        n_rows : int
            Number of rows in the output matrix.
        n_cols : int
            Number of columns in the output matrix.
        rng : np.random.Generator
            A random number generator instance.
    Returns:
        np.ndarray
            A matrix of shape (n_rows, n_cols) with values drawn from a uniform distribution
            in the range [-limit, limit], where limit = sqrt(6 / (n_rows + n_cols)).
    """
    limit = np.sqrt(6 / (n_rows + n_cols))
    return rng.uniform(-limit, limit, (n_rows, n_cols))


def xavier_normal(n_rows, n_cols, rng):
    """
    Generate a random matrix with Xavier normal initialization.
    Parameters: 
        n_rows : int
            Number of rows in the output matrix.
        n_cols : int
            Number of columns in the output matrix.
        rng : np.random.Generator
            A random number generator instance. 
    Returns:
        np.ndarray
            A matrix of shape (n_rows, n_cols) with values drawn from a normal distribution
            with mean 0 and standard deviation sqrt(2 / (n_rows + n_cols)).
    """
    std = np.sqrt(2 / (n_rows + n_cols))
    return rng.normal(0, std, (n_rows, n_cols))

def softmax_row(arr):
    """
    Compute the softmax of each row in a 2D array.
    Parameters:
        arr : np.ndarray
            A 2D array where softmax will be computed along the last axis (rows).
    Returns:
        np.ndarray
            A 2D array of the same shape as `arr`, where each row has been transformed by the softmax function.
    """
    exp_arr = np.exp(arr - np.max(arr, axis=-1, keepdims=True))
    return exp_arr / np.sum(exp_arr, axis=-1, keepdims=True)


def layer_norm(x, gamma, beta, eps):
    """
    Apply layer normalization to the input array `x`.
    Parameters:
        x : np.ndarray
            The input array to be normalized.
        gamma : np.ndarray
            The scale parameter for layer normalization.
        beta : np.ndarray
            The shift parameter for layer normalization.
        eps : float
            A small constant added to the variance to avoid division by zero.
    Returns:
        np.ndarray
            The layer-normalized output array, scaled by `gamma` and shifted by `beta`.
    """
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    normalized_x = (x - mean) / np.sqrt(variance + eps)
    return gamma * normalized_x + beta

def relu(x):
    """
    Apply the ReLU activation function to the input array.
    Parameters:
        x : np.ndarray
            The input array.
    Returns:
        np.ndarray
            The output array after applying the ReLU activation function.
    """
    return np.maximum(0, x)