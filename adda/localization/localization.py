from abc import ABC, abstractmethod
from typing import Tuple, Union

import torch
from torch import Tensor


class Localization(ABC):
    """Abstract base class for localization methods.

    It defines the interface for localization methods that are used to taper the covariance matrices with given
    damping matrices. If the full covariance is not constructed, as in EnKF and EnKS, this damping matrix
    is used to compute the damping matrices in the observation space.
    Kept general to allow different types of localization strategies beyond just matrix-based ones.
    Subclasses must implement the `localize` and `obs_space_loc` methods.
    Attributes:
        damping_matrix (Tensor): The damping (localization) matrix. If the full covariance is available, the Hadamard
        or Schur product localizes the covariance matrix element-wise.
        device: The device on which the tensors are located.
    Methods:
        localize(covariance: Tensor) -> Tensor: Apply localization to the given covariance matrix.
        obs_space_loc(H: Tensor) -> Tuple[Tensor, Tensor]: Compute the localization matrices in the observation space.
    """

    @abstractmethod
    def localize(self, covariance: Tensor) -> Tensor:
        """Apply localization to the given covariance matrix.

        Args:
            covariance (Tensor): The covariance matrix to be localized.

        Returns:
            Tensor: The localized covariance matrix.
        """
        raise NotImplementedError

    @abstractmethod
    def obs_space_loc(self, H: Union[Tensor, torch.sparse_coo_tensor]) -> Tuple[Tensor, Tensor]:
        """Localize the covariance in the observation space using the observation operator H. This is necessary when the
        full covariance matrix is not available and localization needs to be applied in the observation space, e.g., in
        the Ensemble Kalman Filter (EnKF) or Ensemble Kalman Smoother (EnKS).

        Args:
            H (Union[Tensor, torch.sparse_coo_tensor]): The observation operator matrix.

        Returns:
            Tuple[Tensor, Tensor]: The localization matrices in the observation space.
        """
        raise NotImplementedError


class MatLocalization(Localization):
    """Concrete implementation of the Localization class using a given damping matrix. Assumes the observations coincide
    with the state variable locations. Mainly from Evensen et al. Data Assimilation Fundamentals (2022).

    Attributes:
        damping_matrix (Tensor): The damping (localization) matrix.
        device: The device on which the tensors are located.
    """

    def __init__(self, damping_matrix: Tensor, device=None):
        self.damping_matrix = damping_matrix
        self.device = device

    def localize(self, covariance: Tensor) -> Tensor:
        """Apply localization to the given covariance matrix.

        Args:
            covariance (Tensor): The covariance matrix to be localized.

        Returns:
            Tensor: The localized covariance matrix.
        """
        return self.damping_matrix * covariance

    def obs_space_loc(self, H: Union[Tensor, torch.sparse_coo_tensor]) -> Tuple[Tensor, Tensor]:
        """Compute the localization matrices in the observation space.

        Args:
            H (Union[Tensor, torch.sparse_coo_tensor]): The observation operator matrix.

        Returns:
            Tuple[Tensor, Tensor]: The localization matrices in the observation space.
        """
        if H.is_sparse:
            H = H.coalesce()
            _, obs_indices = H.indices()
        else:
            _, obs_indices = (H != 0).nonzero(as_tuple=True)
        obs_indices = obs_indices.to(self.damping_matrix.device)
        rho_nm = self.damping_matrix[:, obs_indices]  # damping for cross-covariance between state and observed indices
        rho_mm = rho_nm[obs_indices]  # damping for the observations
        return rho_mm, rho_nm
