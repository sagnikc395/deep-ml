import numpy as np

def diff(a: np.ndarray) -> np.ndarray:
    """out[0]=a[0]; out[i]=a[i]-a[i-1] for i>0."""
    # Your code here
    # shift the first a little to add it 
    shifted = np.zeros_like(a)
    shifted[1:] = a[:-1]
    return a - shifted