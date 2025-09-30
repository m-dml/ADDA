from functools import partial

import torch
from da_tools.observation.operators import random_sparse_noisy_obs
from da_tools.probability.distributions import DiagonalGaussian
from da_tools.system.state import State
from da_tools.util.initialization import naive_initialization
from mdml_sim.lorenz96 import L96Simulator
from tensordict import TensorDict


def next_step_function(forward_operator, x: State, dt: float, dynamic_inputs: State, static_inputs: State):
    B, T = x.fields.batch_size[:2]
    x_tensor = x.fields.reshape(-1)["x"]  # combine batch and time dimensions, leave others intact
    integrated = forward_operator.integrate(torch.arange(2) * dt, x_tensor)[:, 1]
    integrated = integrated.reshape(
        B, T, *integrated.shape[1:]
    )  # re-split first dimension into batch and time dimensions
    new_fields = TensorDict(x=integrated, batch_size=(B, T))
    return State(new_fields, time_axis=x.time_axis + dt)


def generate_groundtruth_L96(
    n_variables, time_step, nb_steps, nb_steps_burnt=400, forward_operator=L96Simulator(forcing=8)
):
    initial_state = torch.randn(1, n_variables)
    nb_steps_total = nb_steps + nb_steps_burnt
    forecast_steps = torch.arange(0, nb_steps_total) * torch.tensor(time_step, dtype=torch.float64)
    time_series = forward_operator.integrate(time=forecast_steps, state=initial_state).squeeze()
    time_series = time_series[nb_steps_burnt:]
    return State(time_series.reshape(1, *time_series.shape), time_axis=forecast_steps[:nb_steps])


def setup_task_L96(
    n_variables=40,
    time_step=0.01,
    nb_steps=800,
    nb_steps_burnt=400,
    noise_amplitude=1.0,
    p_obs=0.25,
    forcing=8.0,
):
    groundtruth = generate_groundtruth_L96(
        n_variables, time_step, nb_steps, nb_steps_burnt=nb_steps_burnt, forward_operator=L96Simulator(forcing=forcing)
    )
    groundtruth, obs_op, observations = random_sparse_noisy_obs(groundtruth, noise_amplitude, p_obs)
    T = groundtruth.time_axis.nelement()

    model_error_shape = (1, T - 1, n_variables)
    model_error_distribs = DiagonalGaussian(
        torch.zeros(*model_error_shape),
        torch.ones(*model_error_shape),
    )

    m_dyn = partial(next_step_function, L96Simulator(forcing=forcing))

    initialization = naive_initialization(observations)

    return groundtruth, obs_op, observations, m_dyn, initialization, model_error_distribs
