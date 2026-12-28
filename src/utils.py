import numpy as np

def random_normal(n_rows, n_cols, rng):
    return rng.normal(0, 1, (n_rows, n_cols))

def xavier_uniform(n_rows, n_cols, rng):
    limit = np.sqrt(6 / (n_rows + n_cols))
    return rng.uniform(-limit, limit, (n_rows, n_cols))


def xavier_normal(n_rows, n_cols, rng):
    std = np.sqrt(2 / (n_rows + n_cols))
    return rng.normal(0, std, (n_rows, n_cols))

def softmax_row(arr):
    exp_arr = np.exp(arr - np.max(arr, axis=-1, keepdims=True))
    return exp_arr / np.sum(exp_arr, axis=-1, keepdims=True)


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    variance = np.var(x, axis=-1, keepdims=True)
    normalized_x = (x - mean) / np.sqrt(variance + eps)
    return gamma * normalized_x + beta

def relu(x):
    return np.maximum(0, x)