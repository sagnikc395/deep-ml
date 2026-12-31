import torch

def descriptive_statistics(data) -> dict:
    """
    Calculate various descriptive statistics metrics for a given dataset using PyTorch.
    
    Args:
        data: List, torch.Tensor, or array-like of numerical values
    
    Returns:
        Dictionary containing mean, median, mode, variance, standard deviation,
        percentiles (25th, 50th, 75th), and interquartile range (IQR)
    """
    # Your code here
    x = torch.as_tensor(data, dtype=torch.float64).flatten()
    if x.numel() == 0:
        raise ValueError("data must contain at least one value")

    # Percentiles with linear interpolation (same default as NumPy)
    probs = torch.tensor([0.25, 0.50, 0.75], dtype=x.dtype, device=x.device)
    q25, q50, q75 = torch.quantile(x, probs).tolist()

    # Mode: the most frequent value; ties resolve to the smallest
    values, counts = torch.unique(x, return_counts=True)
    mode = values[counts == counts.max()].min().item()

    # Population variance (divides by N)
    variance = torch.var(x, correction=0).item()

    return {
        "mean": x.mean().item(),
        "median": q50,
        "mode": mode,
        "variance": variance,
        "standard_deviation": variance ** 0.5,
        "25th_percentile": q25,
        "50th_percentile": q50,
        "75th_percentile": q75,
        "interquartile_range": q75 - q25,
    }