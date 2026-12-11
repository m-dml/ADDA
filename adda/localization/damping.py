import torch
from torch import Tensor


def gaussian_damping_1d_uniform_grid(n_variables: int, radius: float, periodic_domain: bool) -> Tensor:
    """
    Generates a damping matrix for a 1d system. Assumes the state variables are uniformly spaced.
    The damping value decreases with distance as a Gaussian function.
    Args:
        n_variables (int): The number of state variables in the 1d system.
        radius (float): The radius of the Gaussian damping.
        periodic_domain (bool): Whether the domain is periodic.

    Returns:
        Tensor: A (shape, shape) damping matrix.
    """
    assert radius > 0, "radius must be positive"
    assert isinstance(n_variables, int) and n_variables > 0, "n_variables must be a strictly positive integer"
    coordinates = torch.arange(n_variables)
    dist = (coordinates[:, None] - coordinates).abs()
    if periodic_domain:
        dist = torch.minimum(dist, n_variables - dist)
    return torch.exp(-0.5 * (dist / radius) ** 2)
