import math
from typing import Callable, Dict, List, Union

import torch
from da_tools.util.typing import ListOfStates, State
from tensordict import TensorDict
from torch import searchsorted, Tensor


def rollout(
    m_dyn: Callable,
    output_times: Tensor,
    x0: State,  # dictionary of tensors
    extra_inputs: Union[List, Dict] = None,
) -> ListOfStates:
    """Rollout a time-stepping function over a set of times.

    Args:
        m_dyn (Callable): time stepping function with inputs x, t, dt, extra_inputs
        x0 (State): initial state, generally a dict of tensors, each with a batch dimension
        output_times (torch.Tensor): times relative to initialization to produce output. must be increasing.
                                    optionally includes 0.
        extra_inputs (Union[List, Dict]): extra inputs (e.g. BCs, forcing) for each instance of calling the time
                                    stepping function.

    Returns:
        x (ListOfStates): list of states at each output time, including initial condition
    """

    output_ic = output_times[0] == 0.0
    if not output_ic:
        output_times = torch.cat((torch.zeros(1), output_times), dim=0)

    n_steps = len(output_times) - 1
    dt_all = torch.diff(output_times)
    if extra_inputs is None or isinstance(extra_inputs, TensorDict):
        extra_inputs = [extra_inputs for _ in range(n_steps)]
    else:
        assert len(extra_inputs) == n_steps, "list must have same length as number of time steps"

    x = x0
    x_all = [x0] if output_ic else []
    for t_prev, dt, ei in zip(output_times[:-1], dt_all, extra_inputs):
        x = m_dyn(x, t_prev, dt, ei)

        x_all.append(x)

    return x_all


def allclose(x: State, y: State, **kwargs) -> bool:
    """Wrapper on torch.allclose() to support TensorDict.

    Args:
        x (State): the first data structure
        y (State): the second data structure

    Returns:
        bool: result
    """
    if isinstance(x, TensorDict):
        for k, v in x.items():
            if not torch.allclose(v, y[k], **kwargs):
                return False
        return True
    return torch.allclose(x, y, **kwargs)


def mask_state(x: State, mask: State) -> State:
    """Apply mask to the system state variable(s)

    Args:
        x (State): system state variable(s)
        mask (State): mask with boolean
    """
    if isinstance(x, Tensor):  # assumes one batch dimension, could be user-specified
        assert isinstance(mask, Tensor)
        if x.ndim == mask.ndim + 1:
            mask = mask.unsqueeze(0).expand(x.shape[0], *mask.shape)  # unsqueeze unnecessary?
        assert (
            x.shape == mask.shape
        ), "for tensor inputs x and mask must have the same shape, up to a batch dimension for x"
        return x[mask]
    elif isinstance(x, TensorDict):
        assert isinstance(mask, TensorDict)
        if x.ndim > 0 and mask.ndim == 0:
            mask = mask.expand(x.shape)
        assert x.shape == mask.shape
        x_masked = TensorDict()
        for key, v in x.items():
            assert isinstance(v, Tensor)
            x_masked[key] = mask_state(v, mask[key])
        return x_masked
    else:
        raise ValueError("x and mask must be a tensor or tensordict")


def weighted_mse(x: State, mu: State, sigma: State) -> State:
    """Compute weighted mean squared error.

    Args:
        x (State): system state variable(s)
        mu (State): mean pear each variable
        sigma (State): variance pear each variable
    """
    if isinstance(x, Tensor):
        assert isinstance(mu, Tensor)
        return (((x - mu) / sigma) ** 2).mean()
    elif isinstance(x, TensorDict):
        wmse = torch.Tensor([0.0])
        for key in x.keys():
            wmse += (((x[key] - mu[key]) / sigma[key]) ** 2).mean()
        return wmse
    else:
        raise ValueError("x, mu and sigma must be a tensor or tensordict")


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
