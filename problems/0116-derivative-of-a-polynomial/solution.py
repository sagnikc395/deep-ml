import torch

def poly_term_derivative(c: float, x: float, n: float) -> torch.Tensor:
    """
    Compute the derivative of a polynomial term c * x^n at point x.
    
    Args:
        c: coefficient of the term
        x: point at which to evaluate the derivative
        n: exponent of the term
    
    Returns:
        The value of the derivative at point x as a tensor
    """
    
    c = torch.as_tensor(c,dtype=torch.float64)
    x = torch.as_tensor(x,dtype=torch.float64)
    n = torch.as_tensor(n,dtype=torch.float64)

    zero = torch.zeros(
        torch.broadcast_shapes(c.shape,x.shape,n.shape),
        dtype=x.dtype,
        device=x.device,
    )

    return torch.where(
        n == 0 ,zero,
        c * n * torch.pow(x,n-1)
    )