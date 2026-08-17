import numpy as np
import matplotlib.pyplot as plt
import os
import config

def solve_heat_equation_fdm():
    """
    Solves the 1D heat equation using the Finite Difference Method (FTCS).
    """
    x = np.linspace(0, config.L, config.NX)
    t = np.linspace(0, config.T_MAX, config.NT)
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    
    T = np.zeros((config.NT, config.NX))
    T[0, :] = config.T_0
    T[:, 0] = config.T_HOT
    T[:, -1] = config.T_COLD
    
    for n in range(0, config.NT - 1):
        for i in range(1, config.NX - 1):
            d2T_dx2 = (T[n, i+1] - 2*T[n, i] + T[n, i-1]) / (dx**2)
            T[n+1, i] = T[n, i] + config.ALPHA * dt * d2T_dx2
            
    return x, t, T

def simulate_sensors(x, t, T):
    """
    Extracts simulated noisy sensor readings from the true temperature field.
    """
    sensor_data = {}
    
    # Sub-sample time so we don't have an unrealistic amount of sensor data
    t_sensor = t[::config.SENSOR_RATE]
    
    for pos in config.SENSOR_POSITIONS:
        # Find the closest spatial grid point to the desired sensor position
        idx = (np.abs(x - pos)).argmin()
        
        # Extract the true temperature over time at this location
        true_temp = T[::config.SENSOR_RATE, idx]
        
        # Add Gaussian noise
        noise = np.random.normal(0, config.NOISE_STD, size=true_temp.shape)
        noisy_temp = true_temp + noise
        
        # Store in our dictionary
        sensor_data[f"x_{pos}"] = {
            "time": t_sensor,
            "temp": noisy_temp,
            "true_temp": true_temp # Kept strictly for plotting/comparison
        }
        
    return t_sensor, sensor_data

def save_and_plot_data(x, t, T, t_sensor, sensor_data):
    """
    Saves the data and plots both the continuous field and the discrete sensors.
    """
    os.makedirs('results', exist_ok=True)
    
    # Save the ground truth
    np.savez('results/numerical_truth.npz', x=x, t=t, T=T)
    
    # Save ONLY the noisy sensor data for the PINN to use
    # This acts as our modular data interface (ready for MATLAB later)
    export_dict = {"time": t_sensor, "positions": config.SENSOR_POSITIONS}
    for pos in config.SENSOR_POSITIONS:
        export_dict[f"temp_{pos}"] = sensor_data[f"x_{pos}"]["temp"]
        
    np.savez('results/sensor_data.npz', **export_dict)
    print("Saved ground truth to 'results/numerical_truth.npz'")
    print("Saved sensor measurements to 'results/sensor_data.npz'")
    
    # Plotting Sensors vs Truth
    plt.figure(figsize=(10, 6))
    
    colors = ['red', 'green', 'blue']
    for idx, pos in enumerate(config.SENSOR_POSITIONS):
        data = sensor_data[f"x_{pos}"]
        
        # Plot continuous truth as a line
        plt.plot(data["time"], data["true_temp"], color=colors[idx], 
                 label=f'True T at x={pos}m')
        
        # Plot noisy measurements as scatter dots
        plt.scatter(data["time"], data["temp"], color=colors[idx], 
                    s=10, alpha=0.5, label=f'Sensor Data at x={pos}m')

    plt.title('Simulated Noisy Thermal Sensors vs Ground Truth')
    plt.xlabel('Time (s)')
    plt.ylabel('Temperature (°C)')
    plt.legend()
    plt.grid(True)
    
    plt.savefig('results/sensor_data.png')
    print("Saved plot to 'results/sensor_data.png'")
    plt.show()

if __name__ == "__main__":
    print("Generating numerical ground truth...")
    x, t, T = solve_heat_equation_fdm()
    
    print("Simulating thermal sensors...")
    t_sensor, sensor_data = simulate_sensors(x, t, T)
    
    save_and_plot_data(x, t, T, t_sensor, sensor_data)