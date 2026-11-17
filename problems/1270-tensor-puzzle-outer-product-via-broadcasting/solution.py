import numpy as np

def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Outer product of 1-D arrays a and b via broadcasting."""
    # Your code here
    
    # reshape one array as a column vector(using np.newaxis) and multiply with the other array 
    outer_prod = a[:,np.newaxis] * b 
    return outer_prod
