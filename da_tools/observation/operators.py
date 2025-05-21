from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union

import torch
from da_tools.util.state_space import mask_state, weighted_mse
from da_tools.util.typing import State
from tensordict import TensorDict
from torch import Tensor


class ObservationOperator(ABC):
    """Base class for all observation operators."""

    @abstractmethod
    def log_prob(self, x: State, y: State) -> Tensor:
        """Compute log likelihood probability.

        Args:
            x (State): current state
            y (State): current observed state
        """
        raise NotImplementedError

    @abstractmethod
    def sample(self, x: State) -> State:
        """Sample observations given a state.

        Args:
            x (State): current state
        """
        raise NotImplementedError


class MaskedIidGaussianObsOp(ObservationOperator):
    """Masked Identity Gaussian observation operator.

    Args:
        mask (State): mask fields per each variable
        sigma (State): varience per each variable
    """

    def __init__(self, mask: State, sigma: State):
        super(MaskedIidGaussianObsOp, self).__init__()
        self.mask, self.sigma = mask, sigma

    def log_prob(self, x: State, y: State, normalized: bool = False) -> Tensor:
        """Compute log likelihood probability.

        Args:
            x (State): curren system state variables
            y (State): current observed system state
            normalized (bool): whether to normalize log probability
        """
        yhat = mask_state(x, self.mask)
        logp = -weighted_mse(y, yhat, self.sigma)
        if normalized:
            raise NotImplementedError
        return logp

    def sample(self, x: State) -> State:
        """Sample observations given a state.

        Args:
            x (State): current system state variables
        """
        y_mean = mask_state(x, self.mask)
        return y_mean + torch.ones_like(y_mean) * self.sigma


def generate_mask(
    shape: Union[TensorDict, torch.Size, List, Tuple],
    p_obs: Union[float, torch.Tensor, TensorDict],
    constant_obs_count: bool = True,
) -> State:
    """Generate a random mask for a Tensor-based or Tensordict-based state.

    Args:
        shape (Union[TensorDict, torch.Size, List, Tuple]): _description_
        p_obs (Union[float, torch.Tensor, TensorDict]): _description_
        constant_obs_count (bool, optional): _description_. Defaults to True.

    Returns:
        mask: random mask, a bool Tensor oa Tensordict containing bool Tensors.
    """
    if isinstance(shape, TensorDict) or isinstance(shape, Dict):
        mask = TensorDict()
        for field, s in shape.items():
            mask[field] = generate_mask(torch.Size(s), p_obs[field], constant_obs_count=constant_obs_count)
        return mask
    assert (
        isinstance(shape, List) or isinstance(shape, torch.Size) or isinstance(shape, Tuple)
    ), "invalid input type for shape argument"

    if constant_obs_count:
        field_dim = int(torch.prod(torch.tensor(list(shape), dtype=torch.int)))
        n_obs = int(p_obs * field_dim)
        mask = torch.zeros(field_dim, dtype=bool)
        mask[:n_obs] = True
        mask = mask[torch.randperm(field_dim)].reshape(shape)
    else:
        mask = torch.rand(shape) < p_obs
    return mask


def RandomMaskedIidGaussianObsOp(
    state_shape: Union[TensorDict, torch.Size, List, Tuple],
    sigma: Union[float, torch.Tensor, TensorDict],
    p_obs: Union[float, torch.Tensor, TensorDict],
    constant_obs_count: bool = True,
) -> MaskedIidGaussianObsOp:
    """Generate a random masked iid Gaussian observation operator.

    Args:
        state_shape (Union[TensorDict, torch.Size, List, Tuple]): size of each tensor in the state space
        sigma (Union[float, torch.Tensor, TensorDict],): noise s.d. for each tensor in the state space
        p_obs (Union[float, torch.Tensor, TensorDict],): observation probability for each tensor in the state space
        constant_obs_count (bool): whether to keep the number of observations constant over time

    Returns:
        obs_op (MaskedIidGaussianObsOp): Observation operator with the desired random masking and noise
    """
    mask = generate_mask(state_shape, p_obs, constant_obs_count=constant_obs_count)
    return MaskedIidGaussianObsOp(mask, sigma)
