"""
config.py
Holds all the physical and training parameters for the PINN project.
"""

# --- Domain Parameters ---
L = 1.0          # Length of the 1D domain (meters)
T_MAX = 10.0     # Total simulation time (seconds)

# --- Material Properties ---
ALPHA = 0.01     # Thermal diffusivity (m^2/s)

# --- Boundary and Initial Conditions ---
T_0 = 20.0       # Initial temperature of the rod (Celsius)
T_HOT = 100.0    # Temperature at x = 0 (Celsius)
T_COLD = 20.0    # Temperature at x = L (Celsius)

# --- Numerical Solver Settings (Finite Difference) ---
NX = 100         # Number of spatial grid points
NT = 5000        # Number of time steps (kept high for mathematical stability)

# --- Sensor Settings ---
SENSOR_POSITIONS = [0.2, 0.5, 0.8]  # Locations of the thermal sensors (m)
NOISE_STD = 2.0                     # Standard deviation of sensor noise (Celsius)
SENSOR_RATE = 50                    # Take a measurement every N numerical time steps