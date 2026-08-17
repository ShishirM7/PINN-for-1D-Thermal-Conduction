"""
compare_models.py
Trains a standard Data-Only Neural Network (Normal NN) using ONLY sensor data,
and compares its evaluation metrics and error against the PINN model.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

import config
from pinn import ThermalPINN
from train import load_sensor_data

def train_normal_nn():
    """
    Trains a standard neural network using ONLY sensor data loss (L_data).
    """
    print("Training a Normal (Data-Only) Neural Network for comparison...")
    x_sens, t_sens, T_sens = load_sensor_data()
    sensor_dataset = torch.utils.data.TensorDataset(x_sens, t_sens, T_sens)
    train_loader = torch.utils.data.DataLoader(sensor_dataset, batch_size=32, shuffle=True)
    
    model = ThermalPINN(hidden_dim=64, num_hidden_layers=3)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    epochs = 3000
    for epoch in range(1, epochs + 1):
        model.train()
        for x_batch, t_batch, T_target in train_loader:
            optimizer.zero_grad()
            T_pred = model(x_batch, t_batch)
            loss = criterion(T_pred, T_target)
            loss.backward()
            optimizer.step()
            
    return model

def evaluate_and_compare():
    # 1. Load ground truth
    truth_data = np.load('results/numerical_truth.npz')
    x = truth_data['x']
    t = truth_data['t']
    T_true = truth_data['T']
    
    X_grid, T_grid = np.meshgrid(x, t)
    x_flat = torch.tensor(X_grid.flatten(), dtype=torch.float32).unsqueeze(-1)
    t_flat = torch.tensor(T_grid.flatten(), dtype=torch.float32).unsqueeze(-1)
    
    # 2. Load trained PINN
    pinn_model = ThermalPINN(hidden_dim=64, num_hidden_layers=3)
    pinn_model.load_state_dict(torch.load('models/pinn.pt'))
    pinn_model.eval()
    
    with torch.no_grad():
        T_pinn = pinn_model(x_flat, t_flat).numpy().reshape(X_grid.shape)
        
    pinn_rmse = np.sqrt(np.mean((T_pinn - T_true) ** 2))
    pinn_mae = np.mean(np.abs(T_pinn - T_true))
    
    # 3. Train and Evaluate Normal NN
    normal_model = train_normal_nn()
    normal_model.eval()
    
    with torch.no_grad():
        T_normal = normal_model(x_flat, t_flat).numpy().reshape(X_grid.shape)
        
    normal_rmse = np.sqrt(np.mean((T_normal - T_true) ** 2))
    normal_mae = np.mean(np.abs(T_normal - T_true))
    
    # 4. Print Comparison Table
    print("\n" + "=" * 55)
    print(f"{'MODEL COMPARISON RESULTS':^55}")
    print("=" * 55)
    print(f"{'Model Type':<25} | {'RMSE (°C)':<12} | {'MAE (°C)':<12}")
    print("-" * 55)
    print(f"{'Numerical Truth (FDM)':<25} | {'0.0000':<12} | {'0.0000':<12}")
    print(f"{'Normal NN (Data Only)':<25} | {normal_rmse:<12.4f} | {normal_mae:<12.4f}")
    print(f"{'PINN (Physics-Informed)':<25} | {pinn_rmse:<12.4f} | {pinn_mae:<12.4f}")
    print("=" * 55)
    
    # 5. Plot Comparison Contours
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    
    im0 = axes[0].contourf(X_grid, T_grid, T_true, levels=50, cmap='hot')
    axes[0].set_title('Ground Truth')
    axes[0].set_xlabel('Position x (m)')
    axes[0].set_ylabel('Time t (s)')
    
    im1 = axes[1].contourf(X_grid, T_grid, T_normal, levels=50, cmap='hot')
    axes[1].set_title(f'Normal NN (RMSE: {normal_rmse:.2f})')
    axes[1].set_xlabel('Position x (m)')
    
    im2 = axes[2].contourf(X_grid, T_grid, T_pinn, levels=50, cmap='hot')
    axes[2].set_title(f'PINN (RMSE: {pinn_rmse:.2f})')
    axes[2].set_xlabel('Position x (m)')
    
    fig.colorbar(im2, ax=axes.ravel().tolist(), label='Temperature (°C)')
    plt.savefig('results/model_comparison.png')
    print("Saved comparison plot to 'results/model_comparison.png'")
    plt.show()

if __name__ == "__main__":
    evaluate_and_compare()