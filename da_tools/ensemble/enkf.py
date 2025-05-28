from functools import partial
from typing import Callable, List, Union

import torch
from da_tools.probability.distributions import StateDistribution
from da_tools.util.optimization import optimize
from da_tools.util.state_space import rollout
from da_tools.util.typing import State
from da_tools.observation.operators import observations
from tensordict import TensorDict



def compute_kalman_gain(x, H, R, inflation, no_B=True, no_inverse=True, device='cpu'):
    # seed for reproducibility
    torch.manual_seed(0)
    if device == 'cuda':
        torch.cuda.manual_seed(0)
        
    x = x.clone().to(dtype=torch.float32, device=device)
    H = H.clone().to(dtype=torch.float32, device=device)
    R = R.clone().to(dtype=torch.float32, device=device)

    ensemble_size, state_dim = x.shape
    xp = x - x.mean(axis=0).reshape(1, state_dim)
    # apply inflation
    if inflation != 0.0:
        xp *= inflation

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


def enkf_assimilation(x_ensemble, x_sim, H, R, dynamics, obs_time, inflation=1.0, device="cpu"):
    """_summary_

    Args:
        x_ensemble (_type_): _description_
        x_sim (_type_): _description_
        H (_type_): _description_
        R (_type_): _description_
        dynamics (_type_): _description_
        obs_time (List[int]): _description_
        inflation (float, optional): _description_. Defaults to 1.0.
        device (str, optional): _description_. Defaults to "cpu".

    Returns:
        _type_: _description_
    """
    # x_simulations = torch.zeros(N_ensembles, Nt_after_warmup, Nx)
    
    idx_t_after_warmup = x_ensemble.shape[0]
    N_ens = x_ensemble.shape[1]
    Nx_obs = H.shape[1]  # number of observations
    std_noise = R.sqrt()  # standard deviation of the noise

    x_hat = torch.zeros(idx_t_after_warmup, x_ensemble.shape[1])
    idx_obs = -1

    for step, idx_step in enumerate(idx_t_after_warmup):
        # Analysis step
        if idx_step in obs_time:
            idx_obs += 1
            K = compute_kalman_gain(
                x=x_ensemble,
                H=H[idx_obs],
                R=R,
                inflation=inflation,
                no_B=True,
                no_inverse=True,
                device=device
            )
            for i in range(N_ens):
                y_obs = observations(
                    H[idx_obs], x_sim[step],
                    torch.normal(mean=0.0, std=std_noise, size=(Nx_obs,))
                )
                x_ensemble[i] = x_ensemble[i] + K @ (y_obs - H[idx_obs] @ x_ensemble[i])

        # Compute the analysis mean
        x_hat[step] = torch.mean(x_ensemble, dim=0)
        # Forecast step
        for i in range(N_ens):
            x_ensemble[i] = dynamics(x_ensemble[i])

    return x_hat
