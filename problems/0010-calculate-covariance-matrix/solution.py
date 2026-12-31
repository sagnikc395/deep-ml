import torch

def calculate_covariance_matrix(vectors) -> torch.Tensor:
    """
    Calculate the covariance matrix for given feature vectors using PyTorch.
    Input: 2D array-like of shape (n_features, n_observations).
    Returns a tensor of shape (n_features, n_features).
    """
    v_t = torch.as_tensor(vectors, dtype=torch.float)
    # Your implementation here
    n_obs = v_t.size(1)
    # center each feature 
    centered = v_t - v_t.mean(dim=1,keepdim=True)
    # multiply every pair of features together and then scale it by the observations 
    return (centered @ centered.T) / (n_obs - 1)
