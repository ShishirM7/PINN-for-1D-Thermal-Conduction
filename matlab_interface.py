"""
matlab_interface.py
Provides utility functions to export Python training data into MATLAB-compatible format (.mat)
and ingest MATLAB simulation results into the standard PINN format.
"""

import os
import numpy as np
import scipy.io as sio

def export_to_matlab(data_npz_path='results/sensor_data.npz', mat_output_path='results/sensor_data_from_matlab.mat'):
    """
    Simulates receiving data from MATLAB by reading the existing .npz sensor dataset 
    and exporting it into a .mat structure that a MATLAB engineer would use.
    """
    if not os.path.exists(data_npz_path):
        raise FileNotFoundError(f"Source data not found at {data_npz_path}.")
        
    data = np.load(data_npz_path)
    
    # Extract arrays
    time = data['time']
    positions = data['positions']
    
    mat_dict = {
        'time': time,
        'positions': positions
    }
    
    # Add individual sensor temperature arrays
    for pos in positions:
        mat_dict[f'temp_{pos}'] = data[f'temp_{pos}']
        
    sio.savemat(mat_output_path, mat_dict)
    print(f"[MATLAB Interface] Successfully exported sensor data to MATLAB format: '{mat_output_path}'")

def load_from_matlab(mat_path='results/sensor_data_from_matlab.mat'):
    """
    Demonstrates how the PINN pipeline can ingest a .mat file directly 
    if generated or modified by MATLAB/Simulink.
    """
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"MATLAB .mat file not found at {mat_path}. Run export_to_matlab first!")
        
    mat_data = sio.loadmat(mat_path)
    
    # Extract keys, stripping out MATLAB's internal metadata keys (like '__header__', etc.)
    time = mat_data['time'].flatten()
    positions = mat_data['positions'].flatten()
    
    print(f"[MATLAB Interface] Successfully loaded .mat file from MATLAB workspace.")
    print(f" -> Time steps: {len(time)} | Sensor positions: {positions.tolist()}")
    
    return time, positions, mat_data

if __name__ == "__main__":
    os.makedirs('results', exist_ok=True)
    export_to_matlab()
    load_from_matlab()