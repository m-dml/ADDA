from unittest import TestCase

import torch
from da_tools.observation.operators import RandomMaskedIidGaussianObsOp
from da_tools.probability.distributions import IidGaussian
from da_tools.util.state_space import allclose, rollout
from da_tools.util.typing import State
from da_tools.variational.hard_constraint_4dvar import hc4dvar_single_window
from tensordict import TensorDict


def m_expdecay(x: State, t, dt, extra_inputs):
    return x * torch.exp(-dt)


def m_id(x: State, t, dt, extra_inputs):
    return x


optimizer_pars = dict(
    lr=1e0,
    max_iter=1000,
    max_eval=-1,
    tolerance_grad=1e-12,
    tolerance_change=1e-12,
    history_size=10,
    n_steps=10,
)


def generate_testdata_id(ndims=3, T=5, noise_sd=1.0, p_obs=1.0, use_tensordict=False):
    mu, sigma = torch.zeros(ndims), torch.ones(ndims)
    state_shape = mu.shape
    if use_tensordict:
        mu, sigma, state_shape, p_obs, noise_sd = (
            TensorDict(x=mu),
            TensorDict(x=sigma),
            TensorDict(x=state_shape),
            TensorDict(x=p_obs),
            TensorDict(x=noise_sd),
        )
    prior = IidGaussian(mu, sigma)
    x0_gt = prior.sample()

    output_times = torch.arange(T)
    x_all = rollout(m_id, output_times, x0_gt, None)

    obs_ops = [RandomMaskedIidGaussianObsOp(state_shape, noise_sd, p_obs) for _ in range(T)]
    y_all = [op.sample(x) for x, op in zip(x_all, obs_ops)]

    # get the number of total observations for each location in the state space
    stacked_masks = torch.stack([op.mask for op in obs_ops], dim=0)
    stacked_obs = torch.stack([y for y in y_all], dim=0)
    if use_tensordict:
        stacked_masks, stacked_obs, noise_sd = stacked_masks["x"], stacked_obs["x"], noise_sd["x"]
    n_obs = stacked_masks.sum(dim=0)
    sum_obs = stacked_obs.sum(dim=0)  # get sum of observations for each location in the state space

    posterior_var = 1.0 / (1.0 + n_obs / (noise_sd**2))
    posterior_mean = posterior_var * (0.0 / 1.0 + sum_obs / 1.0)
    posterior_sd = torch.sqrt(posterior_var)
    if use_tensordict:
        posterior_mean, posterior_sd = TensorDict(x=posterior_mean), TensorDict(x=posterior_sd)
    gt_posterior = IidGaussian(posterior_mean, posterior_sd)

    return x_all, y_all, obs_ops, prior, gt_posterior


class TestVariational(TestCase):
    def test_singlewindow(self):
        for use_tensordict in [False, True]:
            x_all, y_all, obs_ops, prior, gt_posterior = generate_testdata_id(use_tensordict=use_tensordict)

            optimizer_class = torch.optim.LBFGS

            x0 = hc4dvar_single_window(
                m_id, y_all, obs_ops, prior=prior, optimizer_class=optimizer_class, optimizer_pars=optimizer_pars
            )
            self.assertTrue(allclose(x0, gt_posterior.mean), msg="incorrect posterior")
