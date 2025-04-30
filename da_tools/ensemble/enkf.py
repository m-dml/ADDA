from functools import partial
from typing import Callable, List, Union

import torch
from da_tools.probability.distributions import StateDistribution
from da_tools.util.optimization import optimize
from da_tools.util.state_space import rollout
from da_tools.util.typing import State
from tensordict import TensorDict


def compute_kalman_gain(x, H, R, no_B=True, no_inverse=True, device='cpu'):
    x = x.to(device)
    H = H.to(device)
    R = R.to(device)
    ensemble_size, state_dim = x.shape
    xp = x - x.mean(axis=0).reshape(1, state_dim)

    if no_B:  # B == x_T @ x
        """
        We want to compute (ignoring factor of ensemble_size - 1):
        1) HBHt = H @ Xt @ X @ Ht = (H @ Xt) @ (X @ Ht) = (X @ Ht).T @ (X @ Ht)
        2) BHt = Xt @ (X @ Ht)
        """
        xHt = xp @ H.T  # (N_ensembles, N_obs)
        HBHt = xHt.T @ xHt / (ensemble_size - 1)  # (N_obs, N_obs)
        BHt = xp.T @ xHt / (ensemble_size - 1)  # (state_dim, N_obs)
    else:
        B = xp.T @ xp  # (state_dim, state_dim)     (100*100*3, 100*100*3)   
        HBHt = H @ B @ H.T        

    M = HBHt + R  # (N_obs, N_obs)
    if no_inverse:
        # K = torch.linalg.solve(M, BHt)  # (state_dim, N_obs)
        K = torch.linalg.solve(M.T, BHt.T).T
    else:
        K = B @ H.T @ torch.linalg.inv(M)

    return K.detach().cpu()

def enkf(x_ensemble, x_sim, H, std_noise, observations, N_ensembles, obs, simulator):
    """
    Ensemble Kalman Filter (EnKF) implementation.
    """
    # EnKF
    # Data assimilation loop
    inflation = 1.2  # Example: Increase inflation factor (Note: inflation factor should be tuned before submitting the assignment)
    x_simulations = torch.zeros(N_ensembles, obs.Nt_after_warmup, Nx)
    x_mean_simulations = torch.zeros(obs.Nt_after_warmup, Nx)
    idx_obs = -1

    for step, idx_step in enumerate(idx_t_after_warmup):
        # Analysis step
        if idx_step in idx_t_obs:
            print('step:', step)
            print('idx_step:', idx_step)
            print('idx_t_obs[0]:', idx_t_obs[0])
            # Get the index of the observation
            idx_obs += 1
            print('idx_obs:', idx_obs)
            # Compute ensemble mean
            x_mean = torch.mean(x_ensemble, dim=0).repeat(N_ensembles, 1)
            print('x_mean.shape:', x_mean.shape)
            # Compute ensemble perturbations
            x_perturbations = x_ensemble - x_mean

            # Apply inflation to the perturbations
            if inflation != 0.0:
                x_perturbations *= inflation 

            # Compute the covariance matrix of perturbations
            B = x_perturbations.T @ x_perturbations / (N_ensembles - 1)
            print('B.shape:', B.shape)
            # Compute the Kalman gain
            # K = B @ H[idx_obs].T @ torch.inverse(H[idx_obs] @ B @ H[idx_obs].T + R)  # (n_dim_x, Nx_obs)
            K = compute_kalman_gain(x_ensemble, H[idx_obs], R, no_B=False, no_inverse=False)
            print('K.shape:', K.shape)

            # Update ensemble
            for i in range(N_ensembles):
                y_obs = observations(H[idx_obs], x_sim[step], torch.normal(mean=0.0, std=std_noise, size=(Nx_obs,)))
                x_ensemble[i] = x_ensemble[i] + K @ (y_obs - H[idx_obs] @ x_ensemble[i])
        
        # Compute the analysis mean
        x_mean = torch.mean(x_ensemble, dim=0)
        x_mean_simulations[step] = x_mean
        print('x_mean.shape:', x_mean.shape)
        rmse = torch.sqrt(torch.mean((x_mean - x_sim[step])**2))
        print(f"Step {step}: RMSE = {rmse:.4f}")

        # Forecast step
        for i in range(N_ensembles):
            x_simulations[i, step] = x_ensemble[i]
            x_ensemble[i] = RK4(lambda xx: lorenz96(xx, F, dt), x_ensemble[i], dt)

    return x_simulations, x_mean_simulations