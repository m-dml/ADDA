from abc import ABC, abstractmethod

from da_tools.util.state_space import weighted_mse
from da_tools.util.typing import State
from tensordict import TensorDict
from torch import randn_like, Tensor


class StateDistribution(ABC):
    """Base class for distributions over states, which themselves can be tensors, dicts or lists."""

    @abstractmethod
    def log_prob(self, x: State) -> float:
        """Compute log probability of state.

        Args:
            x (State): input state
        """
        raise NotImplementedError

    @abstractmethod
    def sample(self) -> State:
        """Sample from distribution on states."""
        raise NotImplementedError

    @property
    @abstractmethod
    def mean(self):
        """Mean of distribution on states."""
        raise NotImplementedError


class DiagonalGaussian(StateDistribution):
    """Diagonal normal distribution for state.

    When mu/sigma are tensors, they should not have a batch dimension.

    When mu/sigma are tensordicts, they can have a batch dimension optionally.

    Args:
        mu (State): mean of distribution per each system variable
        sigma (State): standard deviation of distribution per each system variable
    """

    def __init__(self, mu: State, sigma: State):
        super(DiagonalGaussian, self).__init__()
        self.mu, self.sigma = mu, sigma
        if isinstance(mu, Tensor):
            assert isinstance(sigma, Tensor)
            self.is_tensor, self.is_tensordict = True, False
            assert mu.shape == sigma.shape
        elif isinstance(mu, TensorDict):
            assert isinstance(sigma, TensorDict)
            assert mu.shape == sigma.shape  # for a TensorDict this just compares batch dimensions
            for key in mu.keys():
                assert mu[key].shape == sigma[key].shape
            for key in sigma.keys():
                assert key in mu.keys()
            self.is_tensor, self.is_tensordict = False, True
        else:
            raise ValueError("Invalid type for mu")

    def log_prob(self, x: State, normalized: bool = False) -> Tensor:
        """Compute log probability of state.

        Args:
            x (State): system state variables
            normalized (bool): whether to normalize log probability
        """
        if normalized:
            raise NotImplementedError
        return -weighted_mse(x, self.mu, self.sigma)

    def sample(self, n_samples: int = None) -> State:
        """Sample from the distribution on states.

        Args:
            n_samples (int): number of samples to draw from the distribution
        """
        mu, sigma = self.mu, self.sigma
        if self.is_tensor:
            n_samples = 1 if n_samples is None else n_samples
            mu = mu.unsqueeze(0).expand(n_samples, *self.mu.shape)
            return mu + sigma * randn_like(mu)
        elif self.is_tensordict:
            assert mu.shape == sigma.shape
            if len(mu) == 0:  # mu has no batch dimensions
                n_samples = 1 if n_samples is None else n_samples
                mu, sigma = mu.unsqueeze(0).expand(n_samples), sigma.unsqueeze(0).expand(n_samples)
            else:
                assert n_samples is None, "n_samples cannot be specified when mu/sigma have batch dimensions"
            sample = TensorDict()
            for key, value in self.mu.items():
                sample[key] = value + sigma[key] * randn_like(value)
            return sample

    @property
    def mean(self):
        """Mean of distribution."""
        return self.mu
