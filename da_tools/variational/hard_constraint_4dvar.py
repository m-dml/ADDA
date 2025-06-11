from functools import partial
from typing import Callable, List, Type, Union

import torch
from da_tools.observation.operators import ObservationOperator
from da_tools.probability.distributions import DiagonalGaussian, StateDistribution
from da_tools.util.optimization import optimize
from da_tools.util.state_space import rollout
from da_tools.util.typing import ListOfStates, ObservationSet, State
from da_tools.variational.base import process_4dvar_inputs, sliding_windows
from tensordict import TensorDict
from torch import Tensor
from torch.optim.optimizer import Optimizer


def loss_hc4dvar(
    rollout_func: Callable,
    observations: ObservationSet,
    obs_operators: List[ObservationOperator],
    x0: State,
    prior: StateDistribution = None,
) -> Tensor:
    """Hard constraint 4DVAR objective function.

    Args:
        rollout_func (Callable): _callable that computes rollout
        observations (ObservationSet): observations for each time point
        obs_operators (List[ObservationOperator]): observation operators for each time point
        x0 (State): initial state
        prior (StateDistribution, optional):torch distribution or None

    Returns:
        loss (tensor): negative log likelihood or negative of un-normalized log posterior. only has a batch axis
    """
    x_all = rollout_func(x0)

    logp = Tensor([0.0]) if prior is None else prior.log_prob(x0)
    for x, obs, obs_op in zip(x_all, observations, obs_operators):
        logp += obs_op.log_prob(x, obs)

    return -logp


def hc4dvar_single_window(
    m_dyn: Callable,
    observations: ObservationSet,
    obs_operators: Union[ObservationOperator, List[ObservationOperator]],
    x0_init: State = None,
    observation_times: Tensor = None,
    extra_inputs: Union[List, TensorDict] = None,
    background_prior: StateDistribution = None,
    optimizer_class: Type[Optimizer] = torch.optim.LBFGS,
    optimizer_pars: dict = None,
    n_steps: int = 10,
    verbose: bool = False,
) -> State:
    """Hard constraint 4DVAR for a single window of observations.

    Args:
        m_dyn (Callable): time stepping operator, taking inputs x, t, dt, extra_inputs
        observations (ObservatationSet): tensor or list of observations at each time point
        obs_operators (List[ObservationOperator]): list of observation operators at each time point
        x0_init (State): first guess of initial state. uses prior mean if None.
          Should have a leading time dimension of length 1.
        observation_times (Tensor): list of times to compute rollout. The first of these will be the initial state.
          To use an initial state with no simultaneous observation, use a null observation operator.
        extra_inputs (Union[List, TensorDict]): extra inputs for rollout (e.g. forcing or BCs)
        prior (StateDistribution): prior distribution in initial state
        optimizer_class: class of a pytorch optimizer, default is LBFGS
        optimizer_pars (dict): parameters for optimizer (learning rate etc.)
        n_steps (int): the number of optimization steps
        verbose (bool): if True, print loss at each iteration. default is False
    Returns:
        x0 (State): optimized initial state
    """
    observation_times, extra_inputs, x0_init = process_4dvar_inputs(
        obs_operators, observation_times, extra_inputs, x0_init, background_prior, observations
    )

    rollout_func = partial(rollout, m_dyn, observation_times - observation_times[0], extra_inputs=extra_inputs)

    loss = partial(
        loss_hc4dvar, rollout_func, observations, obs_operators, prior=background_prior
    )  # function of x0 only

    return optimize(loss, x0_init, optimizer_class, optimizer_pars, n_steps, verbose=verbose)


def hc4dvar_sliding_window(
    m_dyn: Callable,
    observations: ObservationSet,  # array or less
    obs_operators: List[ObservationOperator],
    window_duration: Union[float, int],
    shift_fraction: float = 0.25,
    discard_partial: bool = False,
    x0_init: State = None,
    observation_times: Tensor = None,
    extra_inputs: Union[List, TensorDict] = None,
    background_prior: StateDistribution = None,
    background_sd: State = None,
    **kwargs,
) -> ListOfStates:
    """Hard constraint 4DVAR for overlapping windows of observations.

    Args:
        m_dyn (Callable): time stepping operator, taking inputs x, t, dt, extra_inputs
        observations (ObservatationSet): tensor or list of observations at each time point
        obs_operators (List[ObservationOperator]): list of observation operators at each time point
        window_duration (Union[float, int]): window length in time units
        shift_fraction (float, optional): shift as fraction of window. Defaults to 0.25.
        discard_partial (bool, optional): Drop windows extending beyond last obs, default False.
        x0_init (State): first guess of initial state for first window. uses prior mean if None.
          Should have a leading time dimension of length 1.
        observation_times (Tensor): list of times to compute rollout. The first of these will be the initial state.
          To use an initial state with no simultaneous observation, use a null observation operator.
        extra_inputs (Union[List, TensorDict], optional): extra info for dynamics. Defaults to None.
        background_prior (StateDistribution, optional): background prior for first window. Defaults to None.
        background_sd (State, optional): sds for diagonal Gaussian background. Defaults to None.
        optimizer_class: class of a pytorch optimizer, default is LBFGS
        optimizer_pars (dict): parameters for optimizer (learning rate etc.)
        n_steps (int): the number of optimization steps
        verbose (bool): if True, print loss at each iteration. default is False

    Returns:
        ListOfStates: initial state for each assimilation window
    """
    observation_times, extra_inputs, x0_init = process_4dvar_inputs(
        obs_operators, observation_times, extra_inputs, x0_init, background_prior, observations
    )

    windows, idx_ranges = sliding_windows(
        observation_times, window_duration, shift_fraction=shift_fraction, discard_partial=discard_partial
    )

    x0_eachwin = []

    s = 0  # index of first observation in current window
    for (
        i,
        (s, e),
    ) in enumerate(idx_ranges):
        x0 = hc4dvar_single_window(
            m_dyn,
            observations[s:e],
            obs_operators[s:e],
            x0_init=x0_init,
            observation_times=observation_times[s:e],
            extra_inputs=extra_inputs[s : e - 1],
            background_prior=background_prior,
            **kwargs,
        )
        x0_eachwin.append(x0)

        if i + 1 < len(idx_ranges):  # prepare for next window
            next_s = idx_ranges[i + 1][0]
            t_rollout = observation_times[s : next_s + 1] - observation_times[s]
            with torch.no_grad():
                x0_init = rollout(m_dyn, t_rollout, x0, extra_inputs[s:next_s])[-1]
            x0_init = x0_init.clone().detach()
            x0_init.requires_grad_(True)
            mu = x0_init.clone().detach().reshape(background_sd.shape)  # remove batch dimension
            background_prior = DiagonalGaussian(mu, background_sd)

    return x0_eachwin, windows, idx_ranges
