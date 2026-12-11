from unittest import TestCase

import torch
from adda.ensemble.enks import EnKS
from adda.localization.damping import gaussian_damping_1d_uniform_grid
from adda.localization.localization import MatLocalization

# Randomly generate test parameters for the localization tests
state_dim = torch.randint(20, 50, ()).item()
n_members = torch.randint(5, 20, ()).item()
# We choose a damping radius for the localization matrix which is always
# small compared to the state dimension.
damping_radius = 4
# Generate the localization matrix using the Gaussian damping function.
rho = gaussian_damping_1d_uniform_grid(state_dim, radius=damping_radius, periodic_domain=True)
# Select a subset of observations from the state variables.
observations = torch.randperm(state_dim)[:5]  # select 5 random observations
H = torch.eye(state_dim, dtype=torch.float64)[observations]
# Observation error covariance matrix.
R = torch.diag(torch.rand(len(observations), dtype=torch.float64))
# Generate the ensemble of state vectors and compute the sample covariance.
x = torch.randn(n_members, state_dim, dtype=torch.float64)
xp = x - x.mean(0)
C_xx = (xp.T @ xp) / (n_members - 1)

# Initialize the localization object with the generated damping matrix.
localization = MatLocalization(rho)
rho_mm, rho_nm = localization.obs_space_loc(H)


class TestLocalization(TestCase):
    def test_condition_number(self):
        """Test that the localized covariance matrix has full rank and a lower condition number than the original
        covariance matrix."""
        self.assertTrue(torch.linalg.matrix_rank(localization.localize(C_xx)) == state_dim)
        self.assertTrue(torch.linalg.cond(localization.localize(C_xx)) < torch.linalg.cond(C_xx))

    def test_localized_gain(self):
        """Test that the computed Kalman gain with observation space localization matches the kalman gain calculated
        with the localized full state covariance matrix (for linear H)."""
        rho_mm, rho_nm = localization.obs_space_loc(H)
        K = EnKS.compute_kalman_gain(x.unsqueeze(1), H, R, rho_mm=rho_mm, rho_nm=rho_nm)
        self.assertTrue(
            torch.allclose(
                K, localization.localize(C_xx) @ H.T @ torch.linalg.inv(H @ localization.localize(C_xx) @ H.T + R)
            )
        )
