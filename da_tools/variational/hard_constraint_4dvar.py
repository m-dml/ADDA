from functools import partial
from typing import Callable, List, Type, Union

import torch
from da_tools.probability.distributions import StateDistribution
from da_tools.util.optimization import optimize
from da_tools.util.state_space import rollout
from da_tools.util.typing import State
from tensordict import TensorDict
from torch import Tensor
from torch.optim.optimizer import Optimizer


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
    output_times: Tensor = None,
    extra_inputs: Union[List, TensorDict] = None,
    prior: StateDistribution = None,
    optimizer_class: Type[Optimizer] = torch.optim.LBFGS,
    optimizer_pars: dict = None,
    n_steps: int = 10,
    verbose: bool = False,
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
        optimizer_class: class of a pytorch optimizer
        optimizer_pars (dict): parameters for optimizer (learning rate etc.)
        n_steps (int): the number of optimization steps
        verbose (bool): if True, print loss at each iteration. default is False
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
    optimizer_pars = dict() if optimizer_pars is None else optimizer_pars

    if x0_init is None:
        if prior is not None:
            x0_init = prior.mean.unsqueeze(0)  # add batch dimension to prior mean
        else:
            raise ValueError("prior or x0_init must be specified")
    x0 = x0_init.clone().requires_grad_(True)

    if "n_steps" in optimizer_pars:
        n_steps = optimizer_pars["n_steps"]
        del optimizer_pars["n_steps"]

    rollout_func = partial(rollout, m_dyn, output_times, extra_inputs=extra_inputs)

    loss = partial(loss_hc4dvar, rollout_func, observations, obs_operators, prior=prior)  # function of x0 only

    x0 = optimize(loss, x0, optimizer_class, optimizer_pars, n_steps, verbose=verbose)

    return x0
