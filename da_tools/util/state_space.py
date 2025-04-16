from typing import Callable, Dict, List, Union

import torch
from da_tools.util.typing import ListOfStates, State
from tensordict import TensorDict
from torch import Tensor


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
        wmse = 0.0
        for key in x.keys():
            wmse += (((x[key] - mu[key]) / sigma[key]) ** 2).mean()
        return wmse
    else:
        raise ValueError("x, mu and sigma must be a tensor or tensordict")
