"""
physics.py
Contains the heat equation physics, PDE residual calculation, 
and boundary/initial condition loss functions using PyTorch autograd.
"""

import torch
import torch.nn.functional as F
import config

def compute_pde_residual(model, x, t):
    """
    Computes the residual of the 1D heat equation:
    r = dT/dt - alpha * (d2T_dx2) = 0
    """
    T = model(x, t)
    
    # First temporal derivative (dT/dt)
    dT_dt = torch.autograd.grad(
        outputs=T, inputs=t,
        grad_outputs=torch.ones_like(T),
        create_graph=True, retain_graph=True, allow_unused=True
    )[0]
    
    # First spatial derivative (dT/dx)
    dT_dx = torch.autograd.grad(
        outputs=T, inputs=x,
        grad_outputs=torch.ones_like(T),
        create_graph=True, retain_graph=True, allow_unused=True
    )[0]
    
    # Second spatial derivative (d2T_dx2)
    d2T_dx2 = torch.autograd.grad(
        outputs=dT_dx, inputs=x,
        grad_outputs=torch.ones_like(dT_dx),
        create_graph=True, retain_graph=True, allow_unused=True
    )[0]
    
    # Residual: r = dT/dt - alpha * d2T_dx2
    residual = dT_dt - config.ALPHA * d2T_dx2
    return residual

def compute_total_loss(model, sensor_batch, collocation_batch, bc_batch, ic_batch):
    """
    Computes the composite PINN loss combining:
    - Data Loss (from sensors)
    - Physics Loss (PDE residual inside domain)
    - Boundary Condition Loss (at x=0 and x=L)
    - Initial Condition Loss (at t=0)
    """
    # 1. Data Loss
    x_sens, t_sens, T_sens = sensor_batch
    T_pred_sens = model(x_sens, t_sens)
    loss_data = F.mse_loss(T_pred_sens, T_sens)
    
    # 2. Physics Loss (PDE residual -> 0)
    x_colloc, t_colloc = collocation_batch
    residual = compute_pde_residual(model, x_colloc, t_colloc)
    loss_physics = F.mse_loss(residual, torch.zeros_like(residual))
    
    # 3. Boundary Condition Loss
    x_bc, t_bc, T_bc_target = bc_batch
    T_pred_bc = model(x_bc, t_bc)
    loss_bc = F.mse_loss(T_pred_bc, T_bc_target)
    
    # 4. Initial Condition Loss
    x_ic, t_ic, T_ic_target = ic_batch
    T_pred_ic = model(x_ic, t_ic)
    loss_ic = F.mse_loss(T_pred_ic, T_ic_target)
    
    # Total combined loss
    # (We weight physics/BC/IC equally or tweak weights if needed)
    total_loss = loss_data + loss_physics + loss_bc + loss_ic
    
    return total_loss, loss_data, loss_physics, loss_bc, loss_ic

if __name__ == "__main__":
    from pinn import ThermalPINN
    model = ThermalPINN()
    
    # Quick mock test for losses
    x_dummy = torch.tensor([[0.5]], dtype=torch.float32, requires_grad=True)
    t_dummy = torch.tensor([[1.0]], dtype=torch.float32, requires_grad=True)
    T_dummy = torch.tensor([[50.0]], dtype=torch.float32)
    
    loss, ld, lp, lbc, lic = compute_total_loss(
        model, 
        sensor_batch=(x_dummy, t_dummy, T_dummy),
        collocation_batch=(x_dummy, t_dummy),
        bc_batch=(x_dummy, t_dummy, T_dummy),
        ic_batch=(x_dummy, t_dummy, T_dummy)
    )
    print("Loss function shapes and integration verified successfully!")
    print(f"Total Loss: {loss.item():.4f}")