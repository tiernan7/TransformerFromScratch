import numpy as np 

def finite_difference(f, X, h = 1e-5):
    """
    Compute the finite difference approximation of the gradient of Y with respect to X.
    
    Parameters:
    f : callable
        A function that takes an input array X and returns an output array Y.
    X : np.ndarray
        The input array with respect to which we want to compute the gradient.
    h : float
        The small perturbation to use for the finite difference approximation.
        
    Returns:
    np.ndarray
        The finite difference approximation of the gradient of Y with respect to X.
    """
    Xn = X.astype(np.float64, copy=True)
    Y = np.asarray(f(Xn))
    # Create the Jacobian matrix
    J = np.zeros(Y.shape + Xn.shape, dtype=np.float64)
    # Iterate over all indices in X
    for idx in np.ndindex(Xn.shape):

        # Save the original value
        original_value = Xn[idx]
        
        # Perturb positively
        Xn[idx] = original_value + h
        Y_plus = np.array(f(Xn), copy=True)
        
        # Perturb negatively
        Xn[idx] = original_value - h
        Y_minus = np.array(f(Xn), copy=True)
        
        # Restore original value
        Xn[idx] = original_value
        
        # Compute the finite difference approximation
        J[(Ellipsis,) + idx] = (Y_plus - Y_minus) / (2 * h)
        
    return J

def f_dummy(x):
    """
    A simple function that computes the square of its input.
    Parameters:
        x : np.ndarray
            The input array.
    Returns:
        np.ndarray
            The output array where each element is the square of the corresponding input element.
    """
    return x**2

def f_coupled(x):
    """
    A coupled function that computes two outputs based on the input array.
    Parameters:
        x : np.ndarray
            The input array of shape (2,).
    Returns:
        np.ndarray
            The output array of shape (2,) where:
            - The first element is the square of the first input element plus the second input element.
            - The second element is the product of the two input elements.
    """
    return np.array([
        x[0]**2 + x[1],
        x[0] * x[1]
    ])