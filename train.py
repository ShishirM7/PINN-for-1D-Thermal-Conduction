"""
train.py
Loads sensor data, generates collocation/BC/IC points, 
and trains the PINN model using PyTorch. Saves the trained model to models/pinn.pt.
"""

import os
import numpy as np
import torch
import torch.optim as optim

import config
from pinn import ThermalPINN
from physics import compute_total_loss

def load_sensor_data():
    """
    Loads the simulated sensor data generated in Stage 2.
    """
    data_path = 'results/sensor_data.npz'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Sensor data not found at {data_path}. Run data_generator.py first!")
        
    data = np.load(data_path)
    t_sensor = data['time']
    positions = data['positions']
    
    # Flatten sensor points into training pairs (x, t, T)
    x_list = []
    t_list = []
    T_list = []
    
    for pos in positions:
        temp_vals = data[f'temp_{pos}']
        for ti, T_val in zip(t_sensor, temp_vals):
            x_list.append(pos)
            t_list.append(ti)
            T_list.append(T_val)
            
    x_tensor = torch.tensor(x_list, dtype=torch.float32).unsqueeze(-1)
    t_tensor = torch.tensor(t_list, dtype=torch.float32).unsqueeze(-1)
    T_tensor = torch.tensor(T_list, dtype=torch.float32).unsqueeze(-1)
    
    return x_tensor, t_tensor, T_tensor

def generate_training_batches():
    """
    Generates boundary condition (BC), initial condition (IC), 
    and interior collocation points for physics loss enforcement.
    """
    # 1. Boundary Condition Points (x = 0 and x = L)
    # Sample random times between 0 and T_MAX
    num_bc = 500
    t_bc = torch.rand(num_bc, 1) * config.T_MAX
    
    # Left boundary (x = 0, T = T_HOT)
    x_left = torch.zeros_like(t_bc)
    T_left = torch.full_like(t_bc, config.T_HOT)
    
    # Right boundary (x = L, T = T_COLD)
    x_right = torch.full_like(t_bc, config.L)
    T_right = torch.full_like(t_bc, config.T_COLD)
    
    x_bc = torch.cat([x_left, x_right], dim=0)
    t_bc_full = torch.cat([t_bc, t_bc], dim=0)
    T_bc = torch.cat([T_left, T_right], dim=0)
    
    # 2. Initial Condition Points (t = 0, T = T_0)
    num_ic = 500
    x_ic = torch.rand(num_ic, 1) * config.L
    t_ic = torch.zeros_like(x_ic)
    T_ic = torch.full_like(x_ic, config.T_0)
    
    # 3. Interior Collocation Points for PDE Residual (Random x and t inside domain)
    num_colloc = 2000
    x_colloc = torch.rand(num_colloc, 1) * config.L
    t_colloc = torch.rand(num_colloc, 1) * config.T_MAX
    
    # Enable gradient tracking for collocation points (required for autograd physics loss)
    x_colloc.requires_grad_(True)
    t_colloc.requires_grad_(True)
    
    return (x_bc, t_bc_full, T_bc), (x_ic, t_ic, T_ic), (x_colloc, t_colloc)

def train_pinn():
    """
    Main training loop for the PINN model.
    """
    print("Loading sensor measurements...")
    x_sens, t_sens, T_sens = load_sensor_data()
    sensor_batch = (x_sens, t_sens, T_sens)
    
    print("Generating boundary, initial, and collocation point batches...")
    bc_batch, ic_batch, collocation_batch = generate_training_batches()
    
    # Initialize Model
    model = ThermalPINN(hidden_dim=64, num_hidden_layers=3)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 3000  # Configurable training length
    print(f"\nStarting training for {epochs} epochs...")
    
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        
        # Compute combined loss
        total_loss, loss_data, loss_physics, loss_bc, loss_ic = compute_total_loss(
            model, sensor_batch, collocation_batch, bc_batch, ic_batch
        )
        
        # Backpropagation
        total_loss.backward()
        optimizer.step()
        
        # Print progress periodically
        if epoch == 1 or epoch % 500 == 0:
            print(f"Epoch {epoch:4d} | Total Loss: {total_loss.item():.4f} | "
                  f"Data: {loss_data.item():.4f} | Physics: {loss_physics.item():.4f} | "
                  f"BC: {loss_bc.item():.4f} | IC: {loss_ic.item():.4f}")
                  
    # Save trained model weights
    os.makedirs('models', exist_ok=True)
    model_path = 'models/pinn.pt'
    torch.save(model.state_dict(), model_path)
    print(f"\nTraining complete! Saved trained model weights to '{model_path}'")

if __name__ == "__main__":
    train_pinn()