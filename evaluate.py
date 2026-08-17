"""
evaluate.py
Loads the trained PINN model, compares predictions against the numerical ground truth,
calculates error metrics (RMSE, MAE), and generates required evaluation plots.
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

import config
from pinn import ThermalPINN
from physics import compute_pde_residual

def evaluate_model():
    # 1. Load ground truth data
    truth_path = 'results/numerical_truth.npz'
    if not os.path.exists(truth_path):
        raise FileNotFoundError(f"Ground truth not found at {truth_path}. Run data_generator.py first!")
        
    truth_data = np.load(truth_path)
    x = truth_data['x']
    t = truth_data['t']
    T_true = truth_data['T']  # Shape: (NT, NX)
    
    # 2. Load trained PINN model
    model = ThermalPINN(hidden_dim=64, num_hidden_layers=3)
    model.load_state_dict(torch.load('models/pinn.pt'))
    model.eval()
    
    # 3. Generate a meshgrid of (x, t) for full evaluation
    X_grid, T_grid = np.meshgrid(x, t)  # Shapes: (NT, NX)
    
    # Flatten grids to pass into PyTorch model
    x_flat = torch.tensor(X_grid.flatten(), dtype=torch.float32).unsqueeze(-1)
    t_flat = torch.tensor(T_grid.flatten(), dtype=torch.float32).unsqueeze(-1)
    
    # 4. Predict temperature across the entire domain using PINN
    with torch.no_grad():
        T_pred_flat = model(x_flat, t_flat)
        
    T_pred = T_pred_flat.numpy().reshape(X_grid.shape)
    
    # 5. Calculate Metrics (RMSE and MAE)
    rmse = np.sqrt(np.mean((T_pred - T_true) ** 2))
    mae = np.mean(np.abs(T_pred - T_true))
    
    print("=" * 40)
    print("PINN MODEL EVALUATION RESULTS")
    print("=" * 40)
    print(f"RMSE : {rmse:.4f} °C")
    print(f"MAE  : {mae:.4f} °C")
    print("=" * 40)
    
    # 6. Generate Required Plots
    os.makedirs('results', exist_ok=True)
    
    # Plot 1: PINN Temperature Field vs Ground Truth Comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    
    # Ground Truth Contour
    im0 = axes[0].contourf(X_grid, T_grid, T_true, levels=50, cmap='hot')
    axes[0].set_title('Numerical Ground Truth')
    axes[0].set_xlabel('Position x (m)')
    axes[0].set_ylabel('Time t (s)')
    fig.colorbar(im0, ax=axes[0], label='Temperature (°C)')
    
    # PINN Prediction Contour
    im1 = axes[1].contourf(X_grid, T_grid, T_pred, levels=50, cmap='hot')
    axes[1].set_title('PINN Prediction')
    axes[1].set_xlabel('Position x (m)')
    fig.colorbar(im1, ax=axes[1], label='Temperature (°C)')
    
    plt.tight_layout()
    plt.savefig('results/temperature_field.png')
    print("Saved evaluation plot to 'results/temperature_field.png'")
    
    # Plot 2: Prediction Error Field (PINN - True)
    plt.figure(figsize=(8, 5))
    error_field = T_pred - T_true
    plt.contourf(X_grid, T_grid, error_field, levels=50, cmap='coolwarm')
    plt.colorbar(label='Error (°C) [PINN - Truth]')
    plt.title('Prediction Error Field (PINN vs Ground Truth)')
    plt.xlabel('Position x (m)')
    plt.ylabel('Time t (s)')
    plt.savefig('results/prediction_error.png')
    print("Saved error plot to 'results/prediction_error.png'")
    plt.show()

if __name__ == "__main__":
    evaluate_model()