import math
from typing import List, Tuple, Union

import torch
from da_tools.observation.operators import ObservationOperator
from da_tools.probability.distributions import StateDistribution
from da_tools.util.state_space import same_shape
from da_tools.util.typing import ObservationSet, State
from tensordict import TensorDict
from torch import searchsorted, Tensor


def sliding_windows(
    observation_times: Tensor,
    window_duration: Union[float, int],
    shift_fraction: float = 0.25,
    discard_partial: bool = False,
) -> Tensor:
    """Get time windows for sliding window data assimilation.

    Args:
        observation_times (Tensor): times for each observation
        window_duration (Union[float, int]): length of assimilation window in time units
        shift_fraction (float, optional): shift between windows as fraction window length, default 0.25.
        discard_partial (bool, optional): Discard windows extending beyond final observation, defaults False.
    """
    t0 = observation_times[0]
    trange = observation_times[-1] - t0
    shift = window_duration * shift_fraction  # time shift between consecutive windows
    if isinstance(window_duration, int) and shift % 1 == 0 and observation_times.dtype in (torch.int32, torch.int64):
        shift = int(shift)

    if discard_partial:
        n_windows = int((trange - window_duration) // shift)
    else:
        n_windows = math.ceil(trange / shift)  # this doesn't do a window starting on the final obs. correct?
    windows = [(t0 + n * shift, t0 + n * shift + window_duration) for n in range(n_windows)]

    idx_ranges = []  # index ranges into observation_times for each window
    s = 0
    for t_start, t_end in windows:
        s += searchsorted(observation_times[s:], t_start, right=False).item()
        e = (
            s + searchsorted(observation_times[s:], t_end, right=True).item()
        )  # index of first observation after the current window
        idx_ranges.append((s, e))

    return torch.tensor(windows), idx_ranges


def process_4dvar_inputs(
    obs_operators: Union[ObservationOperator, List[ObservationOperator]],
    observation_times: Tensor,
    extra_inputs: Union[List, TensorDict],
    x_init: State,
    background_prior: StateDistribution,
    observations: ObservationSet,
    model_error_distribs: Union[List[StateDistribution], StateDistribution] = None,
) -> Tuple[Tensor, Union[List, Tensor], State]:
    """Check/update inputs for 4dvar routines.

    Args:
        obs_operators: global obs_op, or list of observation operators at each time point
        observation_times (Tensor): list of times to compute rollout
        extra_inputs (Union[List, TensorDict]): extra inputs for rollout (e.g. forcing or BCs)
        x_init (State): first guess for initial state (hard constraint) or all states (weak constraint).
          Uses prior mean if None. should have a leading batch dimension, followed by time dimension for weak
            constraint.
        prior (StateDistribution): prior distribution in initial state
        observations (ObservatationSet): tensor or list of observations at each time point
        model_error_distribs (Union[List[StateDistribution], StateDistribution]): distributions of model errors at
          each time step. Does not support a batch axis.
    """
    global_obs_op = isinstance(
        obs_operators, ObservationOperator
    )  # if True, we compute the likelihood of observations from all time points in a single obs_op.forward() call

    is_weak = model_error_distribs is not None

    if observation_times is None:
        observation_times = torch.arange(len(observations))
    elif not global_obs_op:
        assert observation_times.ndim == 1, "observation times must be 1D"
        assert len(observation_times) == len(observations), "list of obs_ops must have same length as observation set"

    if extra_inputs is None:
        extra_inputs = [TensorDict() for _ in observation_times[:-1]]
    elif isinstance(extra_inputs, TensorDict):
        if extra_inputs.ndim == 0:  # no shared batch dimensions on tensordict
            extra_inputs = [extra_inputs for _ in observation_times[:-1]]  # could also expand the tensordict?
        else:
            assert extra_inputs.ndim == 1 and len(extra_inputs) + 1 == len(
                observation_times
            ), "extra_inputs must be defined for the correct number of time steps"
    else:
        assert isinstance(extra_inputs, list), "extra_inputs must be a TensorDict or list of TensorDicts"

    if x_init is not None:
        x_b1t1 = x_init[0, 0] if is_weak else x_init[0]  # first batch element / time point
        if background_prior is not None:
            assert same_shape(x_b1t1, background_prior.mean), "size mismsatch"
        if is_weak:
            assert x_init.shape[1] == len(observation_times), "sequence length mismatch"
    else:
        assert background_prior is not None, "background_prior or x_init must be specified"
        if is_weak:
            x_init = background_prior.mean.unsqueeze(0).expand(
                len(observation_times), *background_prior.mean.shape
            )  # create time dimension
        x_init = background_prior.mean.unsqueeze(0)  # create batch dimension

    if is_weak:
        if isinstance(model_error_distribs, StateDistribution):
            model_error_distribs.mean.shape[0] + 1 == len(observation_times)
            assert same_shape(
                x_init[0, 1:], model_error_distribs.mean
            ), "dimension mismatch between state sequence and model error prior"
        elif isinstance(model_error_distribs, list):
            assert len(model_error_distribs) + 1 == len(observation_times)
            for mde in model_error_distribs:
                assert same_shape(x_init[0, 0], mde), "dimension mismatch between state sequence and model error prior"
        else:
            raise TypeError("model_error_distribs must be a StateDistribution, list of StateDistribution")

    x_init = (
        x_init.clone().detach().requires_grad_(True)
    )  # might need to change this if we're differentiating through the 4dvar operations
    return observation_times, extra_inputs, x_init
