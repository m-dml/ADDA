from unittest import TestCase

import torch

torch.manual_seed(42)
from time import time

from da_tools.observation.operators import MaskedCRPSObsOp
from da_tools.system.state import State
from da_tools.variational.hard_constraint_4dvar import sampling_hc4dvar_single_window
from tensordict import TensorDict

from .util import setup_task_L96


def sampling_function(parameters, n_samples=128):
    mu, sigma = (
        parameters.fields["mu"].expand(n_samples, *parameters.fields["mu"].shape[1:]),
        parameters.fields["sigma"],
    )
    samples_tensor = mu + sigma * torch.randn_like(mu)
    return State(samples_tensor, time_axis=parameters.time_axis)


class TestVariational(TestCase):
    def test_stochastic_hc4dvar(self):
        print("Running sampling-based hc4dvar test...")
        t0 = time()
        noise_amplitude = 1.0
        groundtruth, obs_op, observations, m_dyn, initialization, _ = setup_task_L96(
            nb_steps=50, noise_amplitude=noise_amplitude
        )
        sampling_func = sampling_function

        obs_op = MaskedCRPSObsOp(obs_op.mask, noise_amplitude)
        initialization = initialization[:, :1]  # first time step only
        initialization = State(
            TensorDict({"mu": initialization.fields["x"], "sigma": torch.ones_like(initialization.fields["x"])})
        )

        assimilated_series = sampling_hc4dvar_single_window(
            m_dyn,
            sampling_func,
            observations,
            obs_op,
            x_init=initialization,
            optimizer_pars={"lr": 1e-2},
            n_steps=30,
        )

        # MSE of the inferred mean with regard to the true initial state
        MSE = torch.mean((assimilated_series.fields["mu"][0, 0] - groundtruth.fields["x"][0, 0]) ** 2)
        print(f"Total computation time for this test: {round(time() - t0, 3)} seconds")
        print(f"MSE of assimilated trajectory: {MSE}")
        self.assertTrue(
            not torch.isnan(assimilated_series.fields["mu"]).any(), msg="There are NaN values in the result."
        )
        self.assertTrue(
            MSE < 0.6,
            msg="The performance is worse than the expected result. This might be due to a change of instance of the assimilation problem.",
        )
