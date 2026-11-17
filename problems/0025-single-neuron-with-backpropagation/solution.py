import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    # Your code here
    # convert to pytorch tensors first 
    X_t = torch.tensor(features,dtype=torch.float64)
    y_t = torch.tensor(labels,dtype=torch.float64)

    # weights and biases tracking 
    w_t = torch.tensor(initial_weights,dtype=torch.float64,requires_grad=True)
    b_t = torch.tensor(initial_bias,dtype=torch.float64,requires_grad=True)

    mse_values = []

    for _ in range(epochs):

        #1. use full batch gradient descent -> in each epoch , perform a single forward pass over all training examples (forward pass logic)
        z = X_t @ w_t + b_t 
        # apply nonlinarity 
        y_hat = torch.sigmoid(z)

        #2. compute the MSE loss and its gradients averaged across the entire batch 
        loss = torch.mean((y_hat - y_t) ** 2)
        
        #4. record the MSE before each update(using the weights at the start of the epoch) so mse_values has length equal to epochs
        mse_values.append(round(loss.item(),4))

        # backward pass 
        loss.backward()

        #3. apply one weight and bias update per epoch 
        with torch.no_grad():
            w_t -= learning_rate * w_t.grad 
            b_t -= learning_rate * b_t.grad

            # zero gradients before the next  iteration 
            w_t.grad.zero_()
            b_t.grad.zero_() 

    #5. return the updated weights, bias and the list of mse_values, each rounded to 4 decimal places.
    return (w_t.detach().numpy(), float(b_t.detach()), mse_values)