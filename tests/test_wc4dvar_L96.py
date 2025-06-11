from unittest import TestCase

import torch
from da_tools.observation.operators import MaskedIidGaussianObsOp, RandomMaskedIidGaussianObsOp
from da_tools.probability.distributions import DiagonalGaussian
from da_tools.util.initialization import naive_initialization
from da_tools.variational.weak_constraint_4dvar import wc4dvar_single_window
from mdml_sim.lorenz96 import L96Simulator

optimizer_pars = {"lr": 1e0}


def generate_groundtruth(
    n_variables, time_step, nb_steps, nb_steps_burnt=400, forward_operator=L96Simulator(forcing=8)
):
    initial_state = torch.randn(1, n_variables)
    nb_steps_total = nb_steps + nb_steps_burnt
    forecast_steps = torch.arange(0, nb_steps_total) * time_step
    time_series = forward_operator.integrate(time=forecast_steps, state=initial_state).squeeze()
    time_series = time_series[nb_steps_burnt:]
    return time_series, forecast_steps[:nb_steps]


class TestVariational(TestCase):
    def test_singlewindow(self):
        forward_operator = L96Simulator(forcing=8.0)
        n_variables = 40
        nb_steps = 800
        end_window_offset = 50
        time_step = 0.01
        noise_amplitude = 1
        obs_proportion = 0.25
        groundtruth, forecast_steps = generate_groundtruth(
            n_variables, time_step, nb_steps, forward_operator=forward_operator
        )
        obs_op = RandomMaskedIidGaussianObsOp(groundtruth.shape, noise_amplitude, obs_proportion)
        observations = obs_op.sample(groundtruth)
        model_error_distribs = DiagonalGaussian(
            torch.zeros(obs_op.mask.shape[0] - end_window_offset - 1, obs_op.mask.shape[1]),
            torch.ones(obs_op.mask.shape[0] - end_window_offset - 1, obs_op.mask.shape[1]),
        )

        def next_step_function(x, t, dt, ei):
            x_shape = x.shape
            integrated = forward_operator.integrate(torch.arange(0, 2 * dt, dt), x.flatten(0, 1))[:, 1]
            return integrated.reshape(tuple(s for s in x_shape))

        initialization_ = naive_initialization(observations, obs_op.mask)
        initialization = torch.zeros(1, obs_op.mask.shape[0] - end_window_offset, obs_op.mask.shape[1])
        with torch.no_grad():
            initialization[:, :] = initialization_[:, : nb_steps - end_window_offset]

        assimilated_series = wc4dvar_single_window(
            next_step_function,
            observations[: int((nb_steps - end_window_offset) * obs_proportion * n_variables)],
            MaskedIidGaussianObsOp(obs_op.mask[: nb_steps - end_window_offset], noise_amplitude),
            model_error_distribs,
            initialization,
            forecast_steps[: nb_steps - end_window_offset],
            optimizer_pars={"lr": 1},
            alpha=1e4,
            n_steps=50,
            verbose=False,
        )

        MSE = torch.mean((assimilated_series[0] - groundtruth[: assimilated_series.shape[1]]) ** 2)
        print(f"MSE of assimilated trajectory: {MSE}")
        self.assertTrue(MSE < 0.02, msg="The performance is worse than usual observed results.")
