import numpy as np
from numpy import einsum

from src.utils import *
from src.configs import MLPConfig


class MLP:
    def __init__(self, config: MLPConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.weights = []
        self.biases = []

        assert isinstance(config, MLPConfig), "config must be an instance of MLPConfig"
        assert isinstance(config.input_size, int) and config.input_size > 0, "input_size must be a positive integer"
        assert isinstance(config.hidden_sizes, list) and all(isinstance(size, int) and size > 0 for size in config.hidden_sizes), "hidden_sizes must be a list of positive integers"
        assert isinstance(config.output_size, int) and config.output_size > 0, "output_size must be a positive integer"

        
        layer_sizes = [config.input_size] + config.hidden_sizes + [config.output_size]

        for i in range(len(layer_sizes) - 1):
            n_rows, n_cols = layer_sizes[i], layer_sizes[i + 1]
            weight_matrix = xavier_uniform(n_rows, n_cols, self.rng)
            bias_vector = np.zeros(n_cols)
            self.weights.append(weight_matrix)
            self.biases.append(bias_vector)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through the MLP.

        Args:
            x (np.ndarray): Input data of shape (batch_size, input_size).

        Returns:
            np.ndarray: Output of the MLP of shape (batch_size, output_size).
        """
        assert isinstance(x, np.ndarray), "Input must be a numpy array"
        assert x.shape[1] == self.config.input_size, f"Input shape must be (batch_size, {self.config.input_size})"
        assert x.ndim == 2, "Input must be a 2D array (must have a batch dimension)"

        assert(len(self.weights) == len(self.biases)), "Weights and biases must have the same length"
        y = x
        for i in range(len(self.weights) - 1):
            y = relu(y @ self.weights[i] + self.biases[i])

        return softmax_row(y @ self.weights[-1] + self.biases[-1])



    def backward(self, As, Zs, ytrue, ypred, loss):
        """
        Backward pass through the MLP. This is a placeholder for the backward pass implementation.

        Args:
            loss: The loss value from the forward pass.

        Returns:
            None
        """
        p = ypred
        y = ytrue
        # Placeholder for backward pass implementation

        dLdZl = p - y
        dLdbl = dLdZl
        dZldAlm1 = self.weights[-1].T
        dLdAlm1 = dLdZl @ dZldAlm1
        dLdWl = As[-1][:, None] @ dLdZl[None, :]
        dAlm1dZlm1 = (Zs[-2] > 0).astype(float)
        dZldZlm1 = dZldAlm1 * dAlm1dZlm1
