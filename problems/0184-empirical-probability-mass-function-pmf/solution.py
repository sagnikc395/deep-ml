import torch

def empirical_pmf(samples: torch.Tensor) -> list:
    """
    Given a 1D tensor of integer samples, return a list of (value, probability)
    pairs sorted by value ascending.
    """
    samples = torch.as_tensor(samples).flatten()
    n = samples.numel()
    if n == 0:
        return []

    # torch.unique returns the distinct values in ascending order by default
    values, counts = torch.unique(samples, return_counts=True)

    return [(v, c / n) for v, c in zip(values.tolist(), counts.tolist())]