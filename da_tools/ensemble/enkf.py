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

def enkf():
    pass

def loss_hc4dvar(
    rollout_func: Callable,
    observations: List,
    obs_operators: List,
    x0: State,
    prior: StateDistribution = None,
):
    """Hard constraint 4DVAR objective function.

    Args:
        x0 (State): initial state
        rollout_func (Callable): callable that computes rollout
        observations (List): observations for each time point
        obs_operators (List[ObservationOperator]): observation operators for each time point
        prior (StateDistribution): torch distribution or None

    Returns:
        loss (float): negative log likelihood or negative of un-normalized log posterior
    """
    x_all = rollout_func(x0)

    logp = 0.0 if prior is None else prior.log_prob(x0)
    for x, obs, obs_op in zip(x_all, observations, obs_operators):
        logp += obs_op.log_prob(x, obs)

    return -logp


def hc4dvar_single_window(
    m_dyn: Callable,
    observations: State,  # array or less
    obs_operators: List,
    x0_init: State = None,
    output_times: torch.Tensor = None,
    extra_inputs: Union[List, TensorDict] = None,
    prior: StateDistribution = None,
    optimizer_pars: dict = None,
) -> State:
    """Hard constraint 4DVAR for a single window of observations.

    Args:
        m_dyn (Callable): time stepping operator, taking inputs x, t, dt, extra_inputs
        observations (State): list of observations at each time point
        obs_operators (List[ObservationOperator]): list of observation operators at each time point
        x0_init (State): first guess of initial state. uses prior mean if None
        output_times (torch.Tensor): list of times to compute rollout
        extra_inputs (Union[List, TensorDict]): extra inputs for rollout (e.g. forcing or BCs)
        prior (StateDistribution): prior distribution in initial state
        optimizer_pars (dict): parameters for optimizer (learning rate etc.)

    Returns:
        x0 (State): optimized initial state
    """
    if output_times is None:
        output_times = torch.arange(len(observations))
    if extra_inputs is None:
        extra_inputs = [TensorDict() for _ in output_times[:-1]]
    elif isinstance(extra_inputs, TensorDict):
        extra_inputs = [extra_inputs for _ in output_times]
    else:
        raise TypeError("extra_inputs must be a TensorDict or list of TensorDicts")

    if x0_init is None:
        if prior is not None:
            x0_init = prior.mean.unsqueeze(0)  # add batch dimension to prior mean
        else:
            raise ValueError("prior or x0_init must be specified")
    x0 = x0_init.clone().requires_grad_(True)

    rollout_func = partial(rollout, m_dyn, output_times, extra_inputs=extra_inputs)

    loss = partial(loss_hc4dvar, rollout_func, observations, obs_operators, prior=prior)  # function of x0 only

    x0 = optimize(loss, x0, optimizer_pars)

    return x0
