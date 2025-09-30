from typing import Callable, Union

import torch
from da_tools.system.state import State
from tensordict import TensorDict
from torch import Tensor


def abs_tensordict(x: TensorDict):
    """Creates a TensorDict where all values are abs of x.

    Args:
        x (TensorDict): input TensorDict
    """
    x_abs = x.copy()
    for field in x.keys():
        x_abs[field] = torch.abs(x[field])
    return x_abs


def rollout(
    m_dyn: Callable,
    output_times: Tensor,
    x0: State,
    dynamic_inputs: State = None,
    static_inputs: State = None,
) -> State:
    """Rollout a time-stepping function over a set of times.

    Args:
        m_dyn (Callable): time stepping function with inputs x, dt, dynamic_inputs, static_inputs
        x0 (State): initial state, a tensor or tensordict, with a batch dimension
        output_times (torch.Tensor): times relative to initialization to produce output. must be increasing.
                                    optionally includes 0.
        dynamic_inputs (State): extra inputs (e.g. BCs, forcing) for each instance of calling the time
                                    stepping function.
        static_inputs (State): extra inputs (e.g. bathymetry) for each instance of calling the time
                                    stepping function.

    Returns:
        x (State): states at each output time. First dimension is batch, second is time.
    """
    assert x0.fields.batch_size[1] == 1, "rollout supports batching, but requires a singleton time dimension"
    t0 = x0.time_axis[0]
    output_ic = output_times[0] == t0
    if not output_ic:
        output_times = torch.cat((torch.full((1,), t0), output_times), dim=0)

    dt_all = torch.diff(output_times)

    x = x0
    x_all = [x0] if output_ic else []
    for i, dt in enumerate(dt_all):
        di = dynamic_inputs[:, i : i + 1] if dynamic_inputs is not None else None
        x = m_dyn(x, dt, di, static_inputs)
        x_all.append(x)

    time_axis = output_times if output_ic else output_times[1:]
    return State(torch.cat([x.fields for x in x_all], dim=1), time_axis=time_axis)


def allclose(x: Union[Tensor, TensorDict], y: Union[Tensor, TensorDict], **kwargs) -> bool:
    """Wrapper on torch.allclose() to support TensorDict.

    Args:
        x (State): the first data structure
        y (State): the second data structure

    Returns:
        bool: result
    """
    if isinstance(x, TensorDict):
        assert x.keys() == y.keys(), "key mismatch"
        for k, v in x.items():
            if not torch.allclose(v, y[k], **kwargs):
                return False
        return True
    return torch.allclose(x, y, **kwargs)


def weighted_sse(x: TensorDict, mu: TensorDict, sigma: TensorDict = None) -> Tensor:
    """Compute weighted sum of squared errors (x - mu) / sigma ** 2.

    Args:
        x (TensorDict): variable(s) for which to calculate the weighted sse
        mu (TensorDict): target for x
        sigma (TensorDict, optional): variance (or inverse weight) for each residual
    """
    wsse = TensorDict(batch_size=x.batch_size)
    nbatchdims = wsse.ndim
    z = x - mu if sigma is None else (x - mu) / sigma
    zsq = z * z
    wsse = torch.zeros(x.batch_size)
    for k, v in z.items():
        dims = tuple(range(nbatchdims, v.ndim))
        wsse += zsq[k].sum(dim=dims)
    return wsse


def ensemble_CRPS(x: TensorDict, y: TensorDict, sigma: TensorDict = None) -> Tensor:
    """Compute continuous ranked probability score (CRPS) of an ensemble of predictions x with regards to a groundtruth
    y.

    Args:
        x (TensorDict): ensemble of predictions. Its fields are of shape (Members, *)
        y (TensorDict): groundtruths. Its fields are of shape (*), expecting to match the dimensions of x.
    """
    crps = TensorDict(batch_size=y.batch_size)
    nbatchdims = crps.ndim

    first_term = (
        torch.mean((x - y.expand_as(x)).abs()) if sigma is None else torch.mean((x - y.expand_as(x)).abs() / sigma)
    )

    second_term = 0
    for member in range(x.shape[0]):
        temp = (
            torch.mean(torch.abs(x[member] - x))
            if sigma is None
            else torch.mean((x[member].expand_as(x) - x).abs() / sigma)
        )
        second_term += temp
    second_term = second_term / (2 * x.shape[0])
    crps_dict = first_term - second_term
    crps = torch.zeros(y.batch_size)
    for k, v in crps_dict.items():
        dims = tuple(range(nbatchdims, v.ndim))
        crps += crps_dict[k].sum(dim=dims)
    return crps


def same_shape(x1: TensorDict, x2: TensorDict):
    """Check whether two TensorDicts have the same dimensions.

    Args:
        x1: first TD
        x2: second TD

    Returns:
        is_same (bool): True if the TDs the same batch/spatial dimensions (for all keys as needed).
    """
    if x1.shape != x2.shape or x1.keys() != x2.keys():
        return False
    for k in x1.keys():
        if x1[k].shape != x2[k].shape:
            return False
    return True
