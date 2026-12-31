import torch
import torch.nn.functional as F

def cosine_similarity(v1: torch.Tensor, v2: torch.Tensor) -> float:
    """
    Calculate the cosine similarity of two vectors using PyTorch.
    Args:
        v1 (torch.Tensor): 1D tensor representing the first vector.
        v2 (torch.Tensor): 1D tensor representing the second vector.
    Returns:
        float: The cosine similarity of the two vectors.
    """
    # Implement your code here
    v1 = torch.as_tensor(v1,dtype=torch.float32)
    v2 = torch.as_tensor(v2,dtype=torch.float32)

    # if v1.ndim != v2.ndim:
    #     # both input vectors must have the same shape
    #     return 0.0
    # elif v1.ndim != 1 or v1.numel() == 0:
    #     return 0.0
    # elif v2.ndim != 1 or v2.numel() == 0:
    #     return 0.0 
    if v1.ndim != 1 or v1.shape != v2.shape or v1.numel() == 0 or v2.numel() == 0:
        return 0.0
    else:
        return F.cosine_similarity(v1,v2,dim=-1).item()