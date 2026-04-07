from unittest import TestCase

import torch
from adda.kalman.filter import kalman_filter
from adda.observation.operators import LinearGaussianObsOp
from adda.probability.distributions import DiagonalGaussian
from adda.system.dynamics import LinearDynamics
from adda.system.state import State
from adda.util.state_space import rollout
from tensordict import TensorDict


def generate_testdata(T=200, obs_noise_sd=0.5, noise_init_sd=0.2, use_tensordict=False):
    """Generate test data for Kalman algorithms."""
    ndims = 3
    mu_init, sigma_init = torch.ones(1, 1, ndims), torch.ones(1, 1, ndims) * noise_init_sd
    if use_tensordict:
        mu_init, sigma_init = (
            TensorDict(x=mu_init, batch_size=(1, 1)),
            TensorDict(x=sigma_init, batch_size=(1, 1)),
        )
    prior = DiagonalGaussian(mu_init, sigma_init)
    if not use_tensordict:
        prior.mean.batch_size, prior.sigma.batch_size = (1, 1), (1, 1)

    x0_gt = State(prior.sample())  # ground truth IC
    # create an almost antisymmetric matrix
    generator_mat = torch.Tensor([[0, 2, 1], [-2, 0, 2], [-1, -2, 0]]) * 0.1 + torch.randn(3, 3) * 0.01
    # our discrete linear system corresponds to the time integration of the almost antisymmetric matrix
    m_dyn = LinearDynamics(torch.matrix_exp(generator_mat))
    dt = 0.01

    x_all_gt = rollout(m_dyn, torch.arange(0, T * dt, dt), x0_gt)  # ground truth rollout

    H = State(torch.Tensor([[[[1, 1, 1], [1, -1, 1]]]]))
    P_chol = State(torch.eye(2).reshape(1, 1, 2, 2) / obs_noise_sd)
    obs_op = LinearGaussianObsOp(H, P_chol)
    observations = obs_op.sample(x_all_gt)

    mu_init = State(mu_init)
    sigma_init = State(torch.eye(ndims).reshape(1, 1, ndims, ndims) * noise_init_sd**2)

    return m_dyn, x_all_gt, observations, obs_op, mu_init, sigma_init


class TestKalman(TestCase):
    def test_kalman_filter(self):
        for use_tensordict in [False, True]:
            m_dyn, x_all_gt, observations, obs_op, mu_init, sigma_init = generate_testdata()

            assimilated = kalman_filter(m_dyn, observations, obs_op, mu_init, sigma_init)

            kf_error = (x_all_gt - assimilated).fields["x"][0].clone()
            RMSE = torch.mean(torch.sqrt(torch.mean(kf_error**2, dim=1)))
            print(f"RMSE of assimilated trajectory: {RMSE}")
            assert RMSE < 0.1, "The Kalman filter performance is worse than usual results."
