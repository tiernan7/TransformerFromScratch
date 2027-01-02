import numpy as np


class Operation:
    """
    Base class for all operations in the computational graph.
    """
    def __init__(self, *inputs):
        self.inputs = inputs
        self.outputs = None
        if not all(isinstance(inp, Operand) for inp in inputs):
            raise ValueError("All inputs must be instances of Operand.")
        outputs = self.forward()
        if not all(isinstance(output , Operand) for output in outputs):
            raise ValueError("Output must be an instance of Operand.")  
        for output in outputs:
            output.set_creator(self)
        self.outputs = outputs

    def __call__(self):
        return self.outputs

    def forward(self):
        raise NotImplementedError


    def backward(self, grad_output):
        raise NotImplementedError

    def zero_grad(self):
        self.upstream_grad = np.zeros_like(self.outputs[0].value)
        for inp in self.inputs:
            inp.zero_grad()

class ReLU(Operation):
    """
    ReLU activation function operation.
    """
    def __init__(self, x: Operand):
        super().__init__(x)

    def forward(self):
        x = self.inputs[0].value
        return (Operand(np.maximum(0, x)), )

    def backward(self):
        raise NotImplementedError

class LayerNorm(Operation):
    """
    Layer normalization operation.
    """
    def __init__(self, x: Operand, gamma: Operand, beta: Operand, eps: float):
        self.eps = eps
        super().__init__(x, gamma, beta)

    def forward(self):
        x = self.inputs[0].value
        gamma = self.inputs[1].value
        beta = self.inputs[2].value

        mu = np.mean(x, axis=-1, keepdims=True)
        sigma = np.sqrt(np.var(x, axis=-1, keepdims=True) + self.eps)
        normalized_x = (x - mu) / sigma
        self.sigma = sigma
        self.mu = mu
        self.x_norm = normalized_x
        return (Operand(gamma * normalized_x + beta), )

    def backward(self, grad_output):
        Z = self.inputs[0].value
        gamma = self.inputs[1].value
        beta = self.inputs[2].value
        Zhat = self.x_norm

        sigma = self.sigma
        mu = self.mu
        x_norm = self.x_norm

        G = grad_output


        G_Zhat = G * gamma[None, None, :]
        G_Z = (1.0 / sigma) * (G_Zhat - np.mean(G_Zhat, axis=-1, keepdims=True) - Zhat * np.mean(G_Zhat * Zhat, axis=-1, keepdims=True))
        axes = tuple(range(G.ndim - 1))
        G_gamma = np.sum(G * Zhat, axis=axes)
        G_beta = np.sum(G, axis=axes)

        # TODO: Fix double-counting on shared DAG paths. inp.backward() currently
        # propagates the full accumulated inp.grad, including contributions that
        # were already propagated. Pass only this path's new contribution to
        # Operand.backward(contribution), and accumulate it there instead.
        for inp, grad in zip(self.inputs, (G_Z, G_gamma, G_beta)):
            inp.grad = grad if inp.grad is None else inp.grad + grad
            inp.backward()


class Operand:
    """
    Base class for all operands (variables) in the computational graph.
    """
    def __init__(self, value: np.ndarray):
        self.value: np.ndarray = value
        self.grad: np.ndarray | None = None
        self.creator: Operation | None = None

    def set_creator(self, operation: Operation):
        self.creator = operation

    def backward(self):
        if self.creator is not None:
            self.creator.backward(self.grad)

        

    def zero_grad(self):
        self.grad = np.zeros_like(self.value)
        if self.creator is not None:
            self.creator.zero_grad()

    def __eq__(self, other):
        if not isinstance(other, Operand):
            return False
        return np.array_equal(self.value, other.value)
        
