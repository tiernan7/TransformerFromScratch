from src import graph

def ReLU(x: graph.Operand) -> graph.Operand:
    """
    Applies the ReLU activation function to the input Operand.
    Parameters:
        x : Operand
            The input operand.
    Returns:
        Operand
            The output operand after applying ReLU.
    """
    return graph.ReLU(x)()[0]


def layer_norm(x: graph.Operand, gamma: graph.Operand, beta: graph.Operand, eps: float) -> graph.Operand:
    """
    Applies layer normalization to the input Operand.
    Parameters:
        x : Operand
            The input operand.
        gamma : Operand
            The scale parameter for layer normalization.
        beta : Operand
            The shift parameter for layer normalization.
        eps : float
            A small constant added to the variance to avoid division by zero.
    Returns:
        Operand
            The output operand after applying layer normalization.
    """
  
    return graph.LayerNorm(x, gamma, beta, eps)()[0]