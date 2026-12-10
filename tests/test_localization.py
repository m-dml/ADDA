import torch
from adda.ensemble.enks import EnKS
from adda.localization.damping import gaussian_damping_1d_uniform_grid
from adda.localization.localization import MatLocalization

state_dim = torch.randint(20, 50, ()).item()
n_members = torch.randint(5, 20, ()).item()
damping_radius = 4
rho = gaussian_damping_1d_uniform_grid((state_dim,), periodic=True, radius=damping_radius)
observations = torch.eye(state_dim, dtype=torch.float64)[0, 1, 2, 3, state_dim - 1]
H = torch.eye(state_dim, dtype=torch.float64)[observations]
R = torch.diag(torch.rand(len(observations), dtype=torch.float64))
x = torch.randn(n_members, state_dim, dtype=torch.float64)
xp = x - x.mean(0)
C_xx = (xp.T @ xp) / (n_members - 1)
localization=MatLocalization(rho)


def test_condition_number():
    """
    Test that the localized covariance matrix has full rank and a lower condition number than the original covariance matrix.
    """ 
    assert torch.linalg.matrix_rank(localization.localize(C_xx)) == state_dim
    assert torch.linalg.cond(localization.localize(C_xx)) < torch.linalg.cond(C_xx)


def test_localized_gain():
    """
    Test that the computed Kalman gain matches the expected formula using the localized covariance matrix.
    """
    K = EnKS.compute_kalman_gain(x.unsqueeze(1), H, R, localization=localization)
    assert torch.allclose(K, C_xx @ H.T @ torch.linalg.inv(H @ C_xx @ H.T + R))