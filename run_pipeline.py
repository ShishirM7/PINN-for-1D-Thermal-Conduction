"""
run_pipeline.py
Automates the entire Thermal PINN workflow from data generation 
to training, evaluation, and benchmarking with a single command.
"""

import subprocess
import sys

def run_script(script_name):
    print(f"\n" + "=" * 60)
    print(f"Running Step: {script_name}")
    print("=" * 60)
    
    # Run the script using the current Python interpreter
    result = subprocess.run([sys.executable, script_name])
    
    if result.returncode != 0:
        print(f"Error: {script_name} failed with exit code {result.returncode}")
        sys.exit(result.returncode)
    else:
        print(f"Successfully completed: {script_name}")

def main():
    print("Starting Complete Thermal PINN Pipeline...")
    
    # Step 1: Generate ground truth and synthetic sensor data
    run_script("data_generator.py")
    
    # Step 2: Train the Physics-Informed Neural Network
    run_script("train.py")
    
    # Step 3: Evaluate performance and generate visual plots
    run_script("evaluate.py")
    
    print("\n" + "=" * 60)
    print("Entire Pipeline Completed Successfully!")
    print("Check the 'results/' and 'models/' directories for outputs.")
    print("=" * 60)

if __name__ == "__main__":
    main()