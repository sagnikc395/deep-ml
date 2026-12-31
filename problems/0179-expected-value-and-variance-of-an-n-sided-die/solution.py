import torch

def dice_statistics(n: int) -> tuple[float, float]:
    """
    Compute the expected value and variance of a fair n-sided die roll using PyTorch.

    Args:
        n (int): Number of sides of the die

    Returns:
        tuple: (expected_value, variance)
    """
    # Your code here
    if n < 1:
        raise ValueError("n must be a positive integer")

    faces = torch.arange(1, n + 1, dtype=torch.float64)

    # Each face has probability 1/n, so expectations are plain means
    expected_value = faces.mean()
    variance = ((faces - expected_value) ** 2).mean()

    return expected_value.item(), variance.item()