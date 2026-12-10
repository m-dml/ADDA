import torch
from torch import Tensor


def gaussian_damping_1d_uniform_grid(shape: int, radius: float, periodic_domain: bool) -> Tensor:
    """
    Generates a damping matrix for a 1d system. Assumes the state variables are uniformly spaced.
    The damping value decreases with distance as a Gaussian function.
    Args:
        shape (int): The number of state variables in the 1d system.
        radius (float): The radius of the Gaussian damping.
        periodic_domain (bool): Whether the domain is periodic.

    Returns:
        Tensor: A (shape, shape) damping matrix.
    """
    assert radius > 0, "radius must be positive"
    assert shape > 0, "shape must be positive"
    coordinates = torch.arange(shape)
    dist = (coordinates[:, None] - coordinates).abs()
    if periodic_domain:
        dist = torch.minimum(dist, shape - dist)
    return torch.exp(-0.5 * (dist / radius) ** 2)
