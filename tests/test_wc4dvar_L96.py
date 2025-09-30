from time import time
from unittest import TestCase

from da_tools.variational.base import assemble_analysis
from da_tools.variational.weak_constraint_4dvar import wc4dvar_single_window, wc4dvar_sliding_window

from .util import setup_task_L96


class TestVariational(TestCase):
    def test_singlewindow(self):
        print("Running single-window weak constraint 4D-Var test...")
        t0 = time()
        groundtruth, obs_op, observations, m_dyn, initialization, model_error_distribs = setup_task_L96()

        assimilated_series = wc4dvar_single_window(
            m_dyn,
            observations,
            obs_op,
            model_error_distribs,
            x_init=initialization,
            optimizer_pars={"lr": 1},
            alpha=1e4,
            n_steps=50,
            verbose=False,
        )

        # sum MSE over space and time:
        MSE = ((assimilated_series - groundtruth).fields["x"] ** 2).mean()

        print(f"MSE of assimilated trajectory = {MSE}")
        print(f"Total computation time for this test: {round(time() - t0, 3)} seconds")
        self.assertTrue(MSE < 0.02, msg="The performance is worse than usual observed results.")

    def test_slidingwindow(
        self, shift_fraction=0.4, discard_partial=False, window_duration_steps=200, nb_steps=800, nb_steps_burnt=400
    ):
        print("Running sliding-window 4D-Var test...")
        t0 = time()

        groundtruth, obs_op, observations, m_dyn, initialization, model_error_distribs = setup_task_L96(
            nb_steps=nb_steps, nb_steps_burnt=nb_steps_burnt
        )

        window_duration = window_duration_steps * (groundtruth.time_axis[1] - groundtruth.time_axis[0])

        x_eachwin, windows, idx_ranges = wc4dvar_sliding_window(
            m_dyn,
            observations,
            obs_op,
            model_error_distribs=model_error_distribs,
            x_init=initialization[:, :window_duration_steps],
            window_duration=window_duration,
            shift_fraction=shift_fraction,
            discard_partial=discard_partial,
            background_prior=None,
            optimizer_pars={"lr": 1},
            alpha=1e4,
            n_steps=50,
            verbose=False,
        )

        is_weak = True

        analysis = assemble_analysis(
            x_eachwin,
            idx_ranges,
            obs_op.time_axis,
            is_weak,
            m_dyn=m_dyn,
        )

        MSE = ((analysis - groundtruth).fields["x"] ** 2).mean()
        print(f"MSE of assimilated trajectory = {MSE}")
        print(f"Total computation time for this test: {round(time() - t0, 3)} seconds")
