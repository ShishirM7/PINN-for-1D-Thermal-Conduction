# PINN for 1D Thermal Conduction

## Overview
This repository uses Physics-Informed Neural Networks (PINNs) to solve the 1D transient heat conduction equation. Classical numerical solvers (such as FEM or FDM) rely on mesh generation and domain discretization. This mesh-free approach embeds PDE residuals into the neural network loss function, enabling continuous space-time temperature approximation.

## Features
* Mesh-free continuous numerical solution of the 1D thermal conduction PDE.
* Automatic differentiation to evaluate spatial and temporal derivatives.
* Enforcement of initial conditions and Dirichlet/Neumann boundary conditions via loss components.
* Quantitative comparison against analytical heat equation solutions.

## Technologies
* Programming Language: Python
* Libraries: PyTorch, NumPy, Matplotlib
* Domain Concepts: Partial Differential Equations, Physics-Informed Neural Networks, Heat Transfer

## Results
* Successfully converged to the analytical temperature distribution across the spatial domain over time.
* Demonstrated smooth spatial derivative evaluation via automatic differentiation.

## Future Improvements
* Extension to 2D thermal conduction domains with complex geometries.
* Parameter estimation for temperature-dependent thermal conductivity.
