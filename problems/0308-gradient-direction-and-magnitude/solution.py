import torch

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient (float)
        - direction: Unit vector (torch.Tensor) in direction of steepest ascent
        - descent_direction: Unit vector (torch.Tensor) in direction of steepest descent
    """
    # Your code here
    
    gradient = torch.as_tensor(gradient,dtype=torch.float64)

    gradient_vector_props = {
        "magnitude": 0.0,
        "direction": [],
        "descent_direction": [],
    }

    # Edge case: empty or zero gradient vector
    if gradient.numel() == 0 or torch.count_nonzero(gradient) == 0:
        gradient_vector_props["direction"] = torch.zeros_like(gradient)
        gradient_vector_props["descent_direction"] = torch.zeros_like(gradient)
        return gradient_vector_props

    # L2 magnitude: sum first, then sqrt (same as torch.linalg.vector_norm(g))
    mag = gradient.square().sum().sqrt()
    unit_ascent = gradient / mag

    gradient_vector_props["magnitude"] = mag.item()
    gradient_vector_props["direction"] = unit_ascent
    gradient_vector_props["descent_direction"] = (-unit_ascent)
    return gradient_vector_props