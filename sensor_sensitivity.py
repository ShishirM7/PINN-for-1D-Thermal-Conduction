"""
sensor_sensitivity.py
Tests PINN performance under varying sensor configurations 
(e.g., 3 sensors vs 2 sensors vs 1 sensor).
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt

import config
from pinn import ThermalPINN
from physics import compute_total_loss
import torch.optim as optim

def run_sensitivity_experiment(sensor_positions):
    """
    Trains a PINN given a specific list of sensor positions and returns the final evaluation RMSE.
    """
    print(f"\n--- Running Experiment with Sensors at: {sensor_positions} ---")
    
    # 1. Load ground truth
    truth_data = np.load('results/numerical_truth.npz')
    x = truth_data['x']
    t = truth_data['t']
    T_true = truth_data['T']  # Fixed variable name here from T to T_true
    
    # 2. Extract specific sensor data subset
    t_sensor = t[::config.SENSOR_RATE]
    x_list, t_list, T_list = [], [], []
    
    for pos in sensor_positions:
        idx = (np.abs(x - pos)).argmin()
        true_temp = T_true[::config.SENSOR_RATE, idx]  # Fixed here as well
        # Add consistent noise
        np.random.seed(42) # Fixed seed for fair comparison
        noise = np.random.normal(0, config.NOISE_STD, size=true_temp.shape)
        noisy_temp = true_temp + noise
        
        for ti, T_val in zip(t_sensor, noisy_temp):
            x_list.append(pos)
            t_list.append(ti)
            T_list.append(T_val)
            
    x_sens = torch.tensor(x_list, dtype=torch.float32).unsqueeze(-1)
    t_sens = torch.tensor(t_list, dtype=torch.float32).unsqueeze(-1)
    T_sens = torch.tensor(T_list, dtype=torch.float32).unsqueeze(-1)
    sensor_batch = (x_sens, t_sens, T_sens)
    
    # 3. Generate standard collocation, BC, and IC batches
    num_bc = 500
    t_bc = torch.rand(num_bc, 1) * config.T_MAX
    x_left = torch.zeros_like(t_bc)
    T_left = torch.full_like(t_bc, config.T_HOT)
    x_right = torch.full_like(t_bc, config.L)
    T_right = torch.full_like(t_bc, config.T_COLD)
    x_bc = torch.cat([x_left, x_right], dim=0)
    t_bc_full = torch.cat([t_bc, t_bc], dim=0)
    T_bc = torch.cat([T_left, T_right], dim=0)
    bc_batch = (x_bc, t_bc_full, T_bc)
    
    num_ic = 500
    x_ic = torch.rand(num_ic, 1) * config.L
    t_ic = torch.zeros_like(x_ic)
    T_ic = torch.full_like(x_ic, config.T_0)
    ic_batch = (x_ic, t_ic, T_ic)
    
    num_colloc = 2000
    x_colloc = torch.rand(num_colloc, 1) * config.L
    t_colloc = torch.rand(num_colloc, 1) * config.T_MAX
    x_colloc.requires_grad_(True)
    t_colloc.requires_grad_(True)
    collocation_batch = (x_colloc, t_colloc)
    
    # 4. Train model quickly (reduced epochs for sensitivity sweep demo)
    model = ThermalPINN(hidden_dim=64, num_hidden_layers=3)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 2000
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        total_loss, _, _, _, _ = compute_total_loss(
            model, sensor_batch, collocation_batch, bc_batch, ic_batch
        )
        total_loss.backward()
        optimizer.step()
        
    # 5. Evaluate RMSE against truth
    X_grid, T_grid = np.meshgrid(x, t)
    x_flat = torch.tensor(X_grid.flatten(), dtype=torch.float32).unsqueeze(-1)
    t_flat = torch.tensor(T_grid.flatten(), dtype=torch.float32).unsqueeze(-1)
    
    model.eval()
    with torch.no_grad():
        T_pred = model(x_flat, t_flat).numpy().reshape(X_grid.shape)
        
    rmse = np.sqrt(np.mean((T_pred - T_true) ** 2))
    print(f"Configuration {sensor_positions} --> Resulting RMSE: {rmse:.4f} °C")
    return rmse

def run_all_sensitivity_tests():
    # Test configurations
    configs = [
        ([0.2, 0.5, 0.8], "3 Sensors (Baseline)"),
        ([0.5],             "1 Sensor (Center Only)"),
        ([0.2, 0.8],        "2 Sensors (Edges)")
    ]
    
    results = []
    for pos_list, label in configs:
        rmse_val = run_sensitivity_experiment(pos_list)
        results.append((label, str(pos_list), rmse_val))
        
    print("\n" + "=" * 65)
    print(f"{'SENSOR SENSITIVITY EXPERIMENT RESULTS':^65}")
    print("=" * 65)
    print(f"{'Configuration Description':<30} | {'Positions':<18} | {'RMSE (°C)':<10}")
    print("-" * 65)
    for label, pos_str, rmse in results:
        print(f"{label:<30} | {pos_str:<18} | {rmse:<10.4f}")
    print("=" * 65)

if __name__ == "__main__":
    run_all_sensitivity_tests()