"""
pinn.py
Defines the PyTorch neural network architecture for the Physics-Informed Neural Network.
"""

import torch
import torch.nn as nn

class ThermalPINN(nn.Module):
    """
    A simple Fully Connected Neural Network (MLP) for 1D thermal prediction.
    Takes spatial position x and time t as inputs, outputs temperature T.
    """
    def __init__(self, hidden_dim=64, num_hidden_layers=3):
        super(ThermalPINN, self).__init__()
        
        layers = []
        
        # Input layer: 2 inputs (x and t) -> first hidden layer
        layers.append(nn.Linear(2, hidden_dim))
        layers.append(nn.Tanh())
        
        # Intermediate hidden layers
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())
            
        # Output layer: hidden_dim -> 1 output (Temperature T)
        layers.append(nn.Linear(hidden_dim, 1))
        
        # Combine all layers sequentially
        self.network = nn.Sequential(*layers)
        
    def forward(self, x, t):
        """
        Forward pass of the network.
        Accepts tensors x and t, concatenates them, and passes them through the MLP.
        """
        # Ensure x and t have the same shape and concatenate along the last dimension
        # Input shape: (Batch_Size, 1) each -> Combined shape: (Batch_Size, 2)
        inputs = torch.cat([x, t], dim=-1)
        return self.network(inputs)

if __name__ == "__main__":
    # Quick sanity check to verify the network initializes and runs properly
    model = ThermalPINN()
    print("PINN Architecture successfully initialized:")
    print(model)
    
    # Test with dummy batch of data
    dummy_x = torch.tensor([[0.2], [0.5], [0.8]], dtype=torch.float32, requires_grad=True)
    dummy_t = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32, requires_grad=True)
    
    predictions = model(dummy_x, dummy_t)
    print("\nTest predictions shape:", predictions.shape)
    print("Test predictions:\n", predictions)