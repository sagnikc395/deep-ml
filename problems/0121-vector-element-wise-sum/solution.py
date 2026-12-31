import torch

def vector_sum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor | int:
    # Return the element-wise sum of vectors 'a' and 'b'.
    # If vectors have different lengths, return -1.
    # if len(a) != len(b):
    #     return -1
    # else:
    #     return torch.add(a,b)
    a = torch.as_tensor(a)
    b = torch.as_tensor(b)

    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        return -1
    return torch.add(a,b)