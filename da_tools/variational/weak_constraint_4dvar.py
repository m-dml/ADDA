from functools import partial
from typing import Callable, List, Type, Union

import torch
from da_tools.observation.operators import ObservationOperator
from da_tools.probability.distributions import StateDistribution
from da_tools.util.optimization import optimize
from da_tools.util.typing import ObservationSet, State
from da_tools.variational.base import process_4dvar_inputs
from tensordict import TensorDict
from torch import Tensor
from torch.optim.optimizer import Optimizer


def loss_wc4dvar(
    one_step_func: Callable,
    observations: List,
    obs_operators: Union[List, ObservationOperator],
    model_error_distribs: Union[List[StateDistribution], StateDistribution],
    x_all: State,
    alpha: float = 1.0,
    background_prior=None,
):
    """

    Args:
        one_step_func: callable that computes advancement of the state by one time step
        observations: observations for each time step
        obs_operators: observation operators for each time step
        model_error_distribs: probability distributions of the model errors at each time step
        x_all (torch.Tensor): optimized states, shape [Batch, Time, Space]
        background_prior: torch distribution or None

    Returns:
        loss: negative log likelihood or negative of unnormalized log posterior
    """
    x0, x1 = x_all[:, :-1], x_all[:, 1:]
    x1_pred = one_step_func(x0)

    logp = (
        0.0 if background_prior is None else background_prior.log_prob(x_all[:, 0])
    )  # background prior on the initial state
    if isinstance(obs_operators, list):
        for x, obs, obs_op in zip(x_all, observations, obs_operators):
            logp += obs_op.log_prob(x, obs)
    else:
        logp += obs_operators.log_prob(x_all, observations)
    if isinstance(model_error_distribs, list):
        for x, x_pred, model_error_distrib in zip(x1, x1_pred, model_error_distribs):
            logp += alpha * model_error_distrib.log_prob(x_pred - x)
    else:
        logp += alpha * model_error_distribs.log_prob(x1_pred - x1)
    return -logp


def wc4dvar_single_window(
    m_dyn: Callable,
    observations: ObservationSet,
    obs_operators: Union[ObservationOperator, List[ObservationOperator]],
    model_error_distribs: Union[List[StateDistribution], StateDistribution],
    x_init: State = None,
    observation_times: Tensor = None,
    extra_inputs: Union[List, TensorDict] = None,
    alpha: float = 1.0,
    background_prior=None,
    optimizer_class: Type[Optimizer] = torch.optim.LBFGS,
    optimizer_pars: dict = None,
    n_steps: int = 10,
    verbose: bool = False,
):
    """Weak constraint 4DVAR for a single window of observations.

    Args:
        m_dyn: time stepping operator, taking inputs x, t, dt, extra_inputs
        observations: list of observations at each time point
        obs_operators: global obs_op, or list of observation operators at each time point
        model_error_distribs: distributions of model errors at each time step
        x_init: first guess of state trajectory. Uses prior mean if None. Should have a leading time dimension.
        observation_times (Tensor): list of times to compute rollout. The first of these will be the initial state.
          To use an initial state with no simultaneous observation, use a null observation operator.
        extra_inputs: extra inputs for rollout (e.g. forcing or BCs)
        background_prior: prior distribution of the state
        optimizer: class of a pytorch optimizer
        optimizer_pars: dictionary containing parameters for optimizer (learning rate etc.)
        n_steps: int indicating the number of optimizer steps
        fixed_time_step: if specified, indicates the fixed time step of the trajectory

    Returns:
        x0: optimized initial state
    """
    observation_times, extra_inputs, x_init = process_4dvar_inputs(
        obs_operators,
        observation_times,
        extra_inputs,
        x_init,
        background_prior,
        observations,
        model_error_distribs=model_error_distribs,
    )

    dt = observation_times.diff()
    assert torch.allclose(dt, dt[0], atol=1e-6), "requirment for fixed time step is not satisfied"

    one_step_func = partial(m_dyn, t=observation_times, dt=dt[0], ei=extra_inputs)  # function of x only

    loss = partial(
        loss_wc4dvar,
        one_step_func,
        observations,
        obs_operators,
        model_error_distribs,
        alpha=alpha,
        background_prior=background_prior,
    )  # function of x only
    x = optimize(loss, x_init, optimizer_class, optimizer_pars, n_steps, verbose)

    return x
