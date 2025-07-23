from typing import Union

import torch
from tensordict import TensorDict
from torch import Tensor
from torch.types import Number


def full_like(x: Union[Tensor, TensorDict], value: Number) -> Union[Tensor, TensorDict]:
    """Creates a copy of a Tensor or TensorDict with all values set to the same fill value.

    Args:
        x (Union[Tensor, TensorDict]): input to be copied and filled
        value (Number): fill value

    Returns:
        Union[Tensor, TensorDict]: filled and copied input
    """
    if isinstance(x, Tensor):
        return torch.full_like(x, value)
    if isinstance(x, TensorDict):
        return torch.full_like(x.detach().clone(), value)  # without this, values in x will be overwritten!
    raise TypeError("input to da_tools.util.data.full_like must be a Tensor or TensorDict")


def as_TensorDict(x: Union[Tensor, TensorDict]):
    """Cast a Tensor to a TensorDict as need, creating a field 'x'."""
    if isinstance(x, Tensor):
        return TensorDict(x=x)
    else:
        assert isinstance(x, TensorDict), "x must be Tensor or TensorDict"
        return x


def isnumber(x):
    """Check if input is a number.

    Args:
        x: input to be tested

    Returns:
        bool: True if x is a float, int, or Tensor with no dimensions and one element.
    """
    return isinstance(x, float) or isinstance(x, int) or (isinstance(x, Tensor) and x.ndim == 0 and x.nelement() == 1)


def impose_batch_size(x: TensorDict, size: torch.Size) -> TensorDict:
    """Assign a batch_size to a TensorDict. Throw an error if the TensorDict has more dimensions the the desired
    batch_size.

    Args:
        x (TensorDict): input
        size (torch.Size): desired batch_size

    Returns:
        TensorDict: updated input
    """
    size = torch.Size(size)
    n = len(size)
    assert x.ndim <= n, "too many input batch dimensions"
    if x.ndim == 0:
        x.batch_size = size
    assert x.batch_size == size, "size mismatch"
    return x
