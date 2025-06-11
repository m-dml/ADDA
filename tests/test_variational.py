from unittest import TestCase

import torch
from da_tools.observation.operators import RandomMaskedIidGaussianObsOp
from da_tools.probability.distributions import DiagonalGaussian
from da_tools.util.state_space import allclose, rollout
from da_tools.util.typing import State
from da_tools.variational.hard_constraint_4dvar import hc4dvar_single_window, hc4dvar_sliding_window
from tensordict import TensorDict


def m_id(x: State, t, dt, extra_inputs):
    return x


optimizer_class = torch.optim.LBFGS


optimizer_pars = dict(
    lr=1e0,
    max_iter=1000,
    max_eval=-1,
    tolerance_grad=1e-12,
    tolerance_change=1e-12,
    history_size=10,
)


n_steps = 10


def generate_testdata_hc_id(ndims=3, T=5, noise_sd=1.0, p_obs=1.0, use_tensordict=False):
    """Generate test data for variational unit algorithms."""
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
    prior = DiagonalGaussian(mu, sigma)
    x0_gt = prior.sample()

    output_times = torch.arange(T)
    x_all = rollout(m_id, output_times, x0_gt, None)

    obs_ops = [RandomMaskedIidGaussianObsOp(state_shape, noise_sd, p_obs) for _ in range(T)]
    y_all = [op.sample(x) for x, op in zip(x_all, obs_ops)]

    return x_all, y_all, obs_ops, prior, noise_sd


def true_posterior_hc_id(obs_ops, y_all, prior, noise_sd=1.0, use_tensordict=False):
    """Get the true posterior for a single-window hard constraint 4dvar test problem with identity dynamics.

    Args:
        obs_ops: observation operatros
        y_all: observations
        prior: prior distribution on initial state

    Returns:
        true_posterior: distribution object for the true posterior
    """
    stacked_masks = torch.stack([op.mask for op in obs_ops], dim=0)
    stacked_obs = torch.stack([y for y in y_all], dim=0)
    if use_tensordict:
        stacked_masks, stacked_obs, noise_sd = stacked_masks["x"], stacked_obs["x"], noise_sd["x"]
    n_obs = stacked_masks.sum(dim=0)
    sum_obs = stacked_obs.sum(dim=0)  # get sum of observations for each location in the state space

    prior_mean = prior.mu["x"] if use_tensordict else prior.mu
    prior_var = prior.sigma["x"] ** 2 if use_tensordict else prior.sigma**2

    posterior_var = 1.0 / (1.0 / prior_var + n_obs / (noise_sd**2))
    posterior_mean = posterior_var * (prior_mean / prior_var + sum_obs / (noise_sd**2))
    posterior_sd = torch.sqrt(posterior_var)
    if use_tensordict:
        posterior_mean, posterior_sd = TensorDict(x=posterior_mean), TensorDict(x=posterior_sd)
    gt_posterior = DiagonalGaussian(posterior_mean, posterior_sd)
    return gt_posterior


class TestVariational(TestCase):
    def test_hc4dvar_singlewindow(self):
        for use_tensordict in [False, True]:
            noise_sd = torch.rand(1).item() * 0.2 + 0.9

            x_all, y_all, obs_ops, prior, noise_sd = generate_testdata_hc_id(
                T=5, noise_sd=noise_sd, use_tensordict=use_tensordict
            )

            x0 = hc4dvar_single_window(
                m_id,
                y_all,
                obs_ops,
                background_prior=prior,
                optimizer_class=optimizer_class,
                optimizer_pars=optimizer_pars,
                n_steps=n_steps,
            )

            gt_posterior = true_posterior_hc_id(obs_ops, y_all, prior, noise_sd=noise_sd, use_tensordict=use_tensordict)

            self.assertTrue(allclose(x0, gt_posterior.mean), msg="incorrect posterior")

    def test_hc4dvar_slidingwindow(self):
        window_duration = 5
        shift_fraction = 0.4

        for use_tensordict in [False, True]:
            for discard_partial in [False, True]:
                noise_sd = torch.rand(1).item() * 0.2 + 0.9

                x_all, y_all, obs_ops, prior, noise_sd = generate_testdata_hc_id(
                    T=10, noise_sd=noise_sd, use_tensordict=use_tensordict
                )

                x0_eachwin, windows, idx_ranges = hc4dvar_sliding_window(
                    m_id,
                    y_all,
                    obs_ops,
                    window_duration=window_duration,
                    shift_fraction=shift_fraction,
                    discard_partial=discard_partial,
                    background_prior=prior,
                    optimizer_class=optimizer_class,
                    optimizer_pars=optimizer_pars,
                    n_steps=n_steps,
                    background_sd=prior.sigma,
                )

                for i, (s, e) in enumerate(idx_ranges):
                    gt_posterior = true_posterior_hc_id(
                        obs_ops[s:e], y_all[s:e], prior, noise_sd=noise_sd, use_tensordict=use_tensordict
                    )

                    if i + 1 < len(idx_ranges):  # prepare for next window
                        prior = DiagonalGaussian(
                            gt_posterior.mu.clone().detach(), prior.sigma.clone().detach()
                        )  # new mean, old (co)variance

                        self.assertTrue(allclose(x0_eachwin[i], gt_posterior.mean), msg="incorrect posterior")
