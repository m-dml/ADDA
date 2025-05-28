from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union

import torch
from da_tools.util.state_space import mask_state, weighted_mse
from da_tools.util.typing import State
from tensordict import TensorDict


class ObservationOperator(ABC):
    """Base class for all observation operators."""

    @abstractmethod
    def log_prob(self, x: State, y: State) -> float:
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


class SparseMatrixObsOp(ObservationOperator):
    """Sparse matrix observation operator.
    Args:
        H (torch.Tensor): sparse matrix
        sigma (State): varience per each variable
    """

    def __init__(self, H: torch.Tensor, sigma: State):
        super(SparseMatrixObsOp, self).__init__()
        self.H = H
        self.sigma = sigma

    def log_prob(self, x: State, y: State) -> float:
        """Compute log likelihood probability.

        Args:
            x (State): current state
            y (State): current observed state
        """
        yhat = self.H @ x
        logp = -weighted_mse(y, yhat, self.sigma)
        return logp

    def sample(self, x: State) -> State:
        """Sample observations given a state.

        Args:
            x (State): current state
        """
        y_mean = self.H @ x
        return y_mean + torch.ones_like(y_mean) * self.sigma

class MaskedIidGaussianObsOp(ObservationOperator):
    """Masked Identity Gaussian observation operator.

    Args:
        mask (State): mask fields per each variable
        sigma (State): varience per each variable
    """

    def __init__(self, mask: State, sigma: State):
        super(MaskedIidGaussianObsOp, self).__init__()
        self.mask, self.sigma = mask, sigma

    def log_prob(self, x: State, y: State, normalized: bool = False) -> float:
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


def RandomMaskedSparseMatrixObsOp(
    state_shape: Union[TensorDict, torch.Size, List, Tuple],
    sigma: Union[float, torch.Tensor, TensorDict],
    p_obs: Union[float, torch.Tensor, TensorDict],
    constant_obs_count: bool = True,
) -> SparseMatrixObsOp:
    """Generate a random masked sparse matrix observation operator.

    Args:
        state_shape (Union[TensorDict, torch.Size, List, Tuple]): size of each tensor in the state space
        sigma (Union[float, torch.Tensor, TensorDict],): noise s.d. for each tensor in the state space
        p_obs (Union[float, torch.Tensor, TensorDict],): observation probability for each tensor in the state space
        constant_obs_count (bool): whether to keep the number of observations constant over time

    Returns:
        obs_op (SparseMatrixObsOp): Observation operator with the desired random masking and noise
    """
    mask = generate_mask(state_shape, p_obs, constant_obs_count=constant_obs_count)
    H_sparse_combined, _, _, _ = generate_H_from_mask(mask)
    return SparseMatrixObsOp(H_sparse_combined, sigma)

# write a function to generate the observation operator from the mask
def generate_H_from_mask(mask):
    mask_indices = []
    H = []
    num_channel = mask.shape[1]
    Nx = mask.shape[2]
    Ny = mask.shape[3]
    for c in range(num_channel):
        indices = torch.nonzero(mask[:, c, ...] == 1, as_tuple=False)
        mask_indices.append(indices)
        H_channel = torch.zeros(len(indices), Nx * Ny)
        H_channel[torch.arange(len(indices)), indices[:, 0] * Ny + indices[:, 1]] = 1
        H.append(H_channel)
    
    H_sparse = [H_channel.to_sparse() for H_channel in H]
    total_obs = sum(H_channel._nnz() for H_channel in H_sparse)  # total number of observations
    row_indices_combined_sparse = torch.arange(total_obs).reshape(1, -1)
    col_indices_combined_sparse = torch.cat([H_channel.indices()[1, :] + c * Nx * Ny for c, H_channel in enumerate(H_sparse)], dim=0).reshape(1, -1)
    indices_combined_sparse = torch.cat((row_indices_combined_sparse, col_indices_combined_sparse), dim=0)
    values_combined_sparse = torch.ones(total_obs).float()

    H_sparse_combined = torch.sparse_coo_tensor(indices_combined_sparse, values_combined_sparse, (total_obs, num_channel * Nx * Ny))

    return H_sparse_combined