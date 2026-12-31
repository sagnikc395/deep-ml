import torch

def quotient_rule_derivative(g_coeffs: list, h_coeffs: list, x: float) -> torch.Tensor:
    """
    Compute the derivative of f(x) = g(x)/h(x) at point x using the quotient rule.
    
    Args:
        g_coeffs: Coefficients of numerator polynomial in descending order
        h_coeffs: Coefficients of denominator polynomial in descending order
        x: Point at which to evaluate the derivative
        
    Returns:
        The derivative value f'(x) as a scalar torch.Tensor
    """
    # Your code here
    g_coeffs = torch.as_tensor(g_coeffs,dtype=torch.float64)
    h_coeffs = torch.as_tensor(h_coeffs,dtype=torch.float64)
    x = torch.as_tensor(x,dtype=torch.float64)

    g_pow = torch.arange(len(g_coeffs) - 1, -1, -1, dtype=torch.float64)
    h_pow = torch.arange(len(h_coeffs) - 1, -1, -1, dtype=torch.float64)

    g = torch.sum(g_coeffs * x ** g_pow)
    h = torch.sum(h_coeffs * x ** h_pow)

    dg = torch.sum(g_coeffs[:-1] * g_pow[:-1] * x ** (g_pow[:-1] - 1))
    dh = torch.sum(h_coeffs[:-1] * h_pow[:-1] * x ** (h_pow[:-1] - 1))

    return (dg * h - g * dh) / (h ** 2)