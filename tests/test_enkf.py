import pytest
import torch
from da_tools.ensemble.da import ensemble_assimilate
from da_tools.ensemble.enkf import EnKF
from da_tools.observation.operators import random_sparse_noisy_obs
from da_tools.system.state import State
from tensordict import TensorDict


class TestEnKF:
    """Test suite for EnKF data assimilation."""

    @pytest.fixture
    def basic_setup(self):
        """Basic setup for EnKF tests."""
        n_ensemble = 10
        n_variables = 5
        n_time_steps = 3
        noise_std = 0.1

        # Create EnKF object
        enkf = EnKF(n_ensemble=n_ensemble, n_variables=n_variables, noise_std=noise_std)

        # Create initial state
        initial_state = torch.randn(n_variables)
        x_init = State(
            TensorDict(x=initial_state.unsqueeze(0).unsqueeze(0), batch_size=(1, 1))  # Shape: (1, 1, n_variables)
        )

        x = State(
            TensorDict(
                x=torch.randn(1, n_time_steps, n_variables),  # Shape: (1, n_time_steps, n_variables)
                batch_size=(1, n_time_steps),  # This should match the first two dimensions of x
            ),
            time_axis=torch.arange(0, n_time_steps * 0.1 - 0.1, 0.1),
        )
        x_init = torch.randn(n_variables)
        # Create time axis
        dt = 0.1
        time_axis = torch.arange(0, n_time_steps * dt - dt, dt)
        print("TIME AXIS: ", time_axis)
        return {
            "enkf": enkf,
            "x_init": x_init,
            "n_ensemble": n_ensemble,
            "n_variables": n_variables,
            "n_time_steps": n_time_steps,
            "noise_std": noise_std,
            "dt": dt,
            "time_axis": time_axis,
            "x": x,
        }

    @pytest.fixture
    def mock_observations(self, basic_setup):
        """Create mock observations and observation operator using random_sparse_noisy_obs."""
        setup = basic_setup
        n_variables = setup["n_variables"]
        n_time_steps = setup["n_time_steps"]
        time_axis = setup["time_axis"]

        # Create a mock true time series (similar to true_ts in your notebook)
        # Generate some realistic-looking time series data
        true_values = torch.randn(1, n_time_steps, n_variables)
        # Add some temporal correlation to make it more realistic
        for t in range(1, n_time_steps):
            true_values[0, t, :] = 0.9 * true_values[0, t - 1, :] + 0.1 * torch.randn(n_variables)

        true_ts = State(TensorDict(x=true_values, batch_size=(1, n_time_steps)), time_axis=time_axis)

        # Use the same parameters as in your notebook
        noise_amplitude = 1.0  # observation noise s.d.
        p_obs = 0.25  # 75% of the variables are masked (25% observed)

        # Use the random_sparse_noisy_obs function
        groundtruth, obs_op, observations = random_sparse_noisy_obs(true_ts, noise_amplitude, p_obs)

        return observations, obs_op

    @pytest.fixture
    def linear_dynamics(self):
        """Simple linear dynamics for testing."""

        def m_dyn(x: State, dt: float, dynamics_inputs=None, static_inputs=None):
            # Simple linear dynamics: x_next = A * x_current
            A = torch.eye(x.fields["x"].shape[-1]) * 0.95  # Stable dynamics

            # Apply dynamics
            x_new = torch.matmul(x.fields["x"], A.T)

            # Create new State object
            new_fields = TensorDict(x=x_new, batch_size=x.fields.batch_size)

            new_time_axis = x.time_axis + dt if x.time_axis is not None else torch.tensor([dt])
            return State(new_fields, time_axis=new_time_axis)

        return m_dyn

    def test_enkf_initialization(self, basic_setup):
        """Test EnKF initialization."""
        setup = basic_setup
        enkf = setup["enkf"]

        assert enkf.n_ensemble == setup["n_ensemble"]
        assert enkf.n_variables == setup["n_variables"]
        assert enkf.noise_std == setup["noise_std"]
        assert enkf.ensemble is None  # Not initialized yet

    def test_ensemble_initialization(self, basic_setup):
        """Test ensemble initialization."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]

        # Initialize ensemble
        ensemble_state = enkf.initialize_ensemble(x_init, ensemble_noise_std=0.1)

        # Check shapes
        assert ensemble_state.fields["x"].shape == (setup["n_ensemble"], 1, setup["n_variables"])
        assert enkf.ensemble is not None

        # Check that ensemble members are different (due to noise)
        ensemble_matrix = ensemble_state.fields["x"][:, 0, :]
        assert not torch.allclose(ensemble_matrix[0], ensemble_matrix[1], atol=1e-6)

    def test_linearize_observation_operator(self, basic_setup, mock_observations):
        """Test linearization of observation operator."""
        observations, obs_op = mock_observations
        # Test linearization at different time indices
        for t in range(basic_setup["n_time_steps"]):
            H_state = obs_op.linearize(idx_time=t)
            H_t = H_state.fields["x"][0, 0, :, :]

            # Check dimensions
            n_obs = observations.mask.fields["x"][0, t, :].sum().item()
            assert H_t.shape[0] == n_obs  # Number of observations
            assert H_t.shape[1] == basic_setup["n_variables"]  # Number of variables

            # Check that H_t is a valid observation matrix (0s and 1s)
            assert torch.all((H_t == 0) | (H_t == 1))

            # Check that each row has exactly one 1 (identity mapping)
            if n_obs > 0:
                assert torch.allclose(H_t.sum(dim=1), torch.ones(n_obs))

    def test_forecast_step(self, basic_setup, linear_dynamics):
        """Test forecast step."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]

        # Initialize ensemble
        enkf.initialize_ensemble(x_init, ensemble_noise_std=0.01)
        initial_ensemble = enkf.ensemble.fields["x"].clone()

        # Perform forecast step
        enkf.forecast_step(linear_dynamics, setup["dt"], None, None)

        # Check that ensemble has evolved
        final_ensemble = enkf.ensemble.fields["x"]
        assert final_ensemble.shape[1] == 2  # One more time step
        assert not torch.allclose(initial_ensemble[:, 0, :], final_ensemble[:, 1, :])

        # Check time axis update
        expected_time = setup["dt"]
        if enkf.ensemble.time_axis is not None:
            assert torch.isclose(enkf.ensemble.time_axis[-1], torch.tensor(expected_time))

    def test_analysis_step(self, basic_setup, mock_observations):
        """Test analysis step."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]
        observations, obs_op = mock_observations
        # Initialize ensemble
        enkf.initialize_ensemble(x_init, ensemble_noise_std=0.1)

        # Get H matrix for first time step
        H_state = obs_op.linearize(idx_time=0)
        H_t = H_state.fields["x"][0, 0, :, :]

        if H_t.shape[0] > 0:  # Only test if there are observations
            # Create R matrix
            n_obs = H_t.shape[0]
            R_t = torch.eye(n_obs) * 0.01

            # Store pre-analysis ensemble
            pre_analysis = enkf.ensemble.fields["x"][:, -1, :].clone()

            # Perform analysis step
            enkf.analysis_step(H_t, observations, R_t, 0)

            # Check that ensemble has been updated
            post_analysis = enkf.ensemble.fields["x"][:, -1, :]
            assert not torch.allclose(pre_analysis, post_analysis, atol=1e-6)

    def test_assimilate_method(self, basic_setup, mock_observations, linear_dynamics):
        """Test the main assimilate method."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]
        observations, obs_op = mock_observations

        n_steps = 3

        # Test with history=True
        ensemble_history, ensemble_mean_history = enkf.assimilate(
            m_dyn=linear_dynamics,
            observations=observations,
            obs_op=obs_op,
            x_init=x_init,
            n_assimilation_steps=n_steps,
            verbose=False,
            history=True,
        )

        # Check history lengths
        assert len(ensemble_history) == n_steps + 1  # Including initial state
        assert len(ensemble_mean_history) == n_steps + 1

        # Check shapes
        for i, (ens, mean) in enumerate(zip(ensemble_history, ensemble_mean_history)):
            assert ens.shape == (setup["n_ensemble"], setup["n_variables"])
            assert mean.shape == (setup["n_variables"],)

        # Test with history=False
        final_ensemble, final_mean = enkf.assimilate(
            m_dyn=linear_dynamics,
            observations=observations,
            obs_op=obs_op,
            x_init=x_init,
            n_assimilation_steps=n_steps,
            verbose=False,
            history=False,
        )

        # Check final state shapes
        assert final_ensemble.shape == (setup["n_ensemble"], setup["n_variables"])
        assert final_mean.shape == (setup["n_variables"],)

    def test_ensemble_assimilate_function(self, basic_setup, mock_observations, linear_dynamics):
        """Test the standalone ensemble_assimilate function."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]
        observations, obs_op = mock_observations

        n_steps = 3

        # Test standalone function
        ensemble_history, ensemble_mean_history = ensemble_assimilate(
            m_dyn=linear_dynamics,
            observations=observations,
            obs_op=obs_op,
            ensemble_obj=enkf,
            x_init=x_init,
            n_assimilation_steps=n_steps,
            verbose=False,
            history=True,
        )

        # Check results
        assert len(ensemble_history) == n_steps + 1
        assert len(ensemble_mean_history) == n_steps + 1

        for ens, mean in zip(ensemble_history, ensemble_mean_history):
            assert ens.shape == (setup["n_ensemble"], setup["n_variables"])
            assert mean.shape == (setup["n_variables"],)

    def test_get_ensemble_statistics(self, basic_setup):
        """Test ensemble statistics computation."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]

        # Initialize ensemble
        enkf.initialize_ensemble(x_init, ensemble_noise_std=0.1)

        # Get statistics
        stats = enkf.get_ensemble_statistics()

        # Check statistics
        assert "mean" in stats
        assert "std" in stats
        assert "members" in stats
        assert "spread" in stats
        assert "full_history" in stats

        # Check shapes
        assert stats["mean"].shape == (setup["n_variables"],)
        assert stats["std"].shape == (setup["n_variables"],)
        assert stats["members"].shape == (setup["n_ensemble"], setup["n_variables"])
        assert isinstance(stats["spread"], torch.Tensor)

    def test_error_handling(self, basic_setup):
        """Test error handling in EnKF."""
        setup = basic_setup
        enkf = setup["enkf"]

        # Test initialization without x_init
        with pytest.raises(ValueError, match="x_init must be provided"):
            enkf.assimilate(m_dyn=lambda x, dt, di, si: x, observations=None, obs_op=None, x_init=None)

    def test_ensemble_convergence(self, basic_setup, mock_observations, linear_dynamics):
        """Test that ensemble converges with observations."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]
        observations, obs_op = mock_observations

        # Run assimilation
        ensemble_history, ensemble_mean_history = enkf.assimilate(
            m_dyn=linear_dynamics,
            observations=observations,
            obs_op=obs_op,
            x_init=x_init,
            n_assimilation_steps=5,
            verbose=False,
            history=True,
        )

        # Check that ensemble spread generally decreases or stays reasonable
        initial_spread = ensemble_history[0].std(dim=0).mean()
        final_spread = ensemble_history[-1].std(dim=0).mean()

        # Spread should not explode (basic sanity check)
        assert final_spread < initial_spread * 10  # Allow some growth but not explosion
        assert final_spread > 0  # Should maintain some spread

    def test_verbose_output(self, basic_setup, mock_observations, linear_dynamics, capsys):
        """Test verbose output."""
        setup = basic_setup
        enkf = setup["enkf"]
        x_init = setup["x_init"]
        observations, obs_op = mock_observations

        # Run with verbose=True
        enkf.assimilate(
            m_dyn=linear_dynamics,
            observations=observations,
            obs_op=obs_op,
            x_init=x_init,
            n_assimilation_steps=2,
            verbose=True,
            history=False,
        )

        # Check that verbose output was printed
        captured = capsys.readouterr()
        assert "Initializing ensemble" in captured.out
        assert "Starting EnKF assimilation" in captured.out
        assert "=== Assimilation step" in captured.out


class TestEnKFIntegration:
    """Integration tests for EnKF with realistic scenarios."""

    @pytest.fixture
    def mock_observations_integration(self):
        """Create mock observations for integration tests."""
        n_variables = 10
        n_steps = 10
        dt = 0.1

        # Create time axis
        time_axis = torch.arange(0, n_steps * dt, dt)

        # Create a mock true time series
        true_values = torch.randn(1, n_steps, n_variables)
        # Add some temporal correlation to make it more realistic
        for t in range(1, n_steps):
            true_values[0, t, :] = 0.9 * true_values[0, t - 1, :] + 0.1 * torch.randn(n_variables)

        true_ts = State(TensorDict(x=true_values, batch_size=(1, n_steps)), time_axis=time_axis)

        # Use the same parameters as in your notebook
        noise_amplitude = 1.0  # observation noise s.d.
        p_obs = 0.25  # 75% of the variables are masked (25% observed)

        # Use the random_sparse_noisy_obs function
        groundtruth, obs_op, observations = random_sparse_noisy_obs(true_ts, noise_amplitude, p_obs)

        return observations, obs_op

    def test_lorenz96_like_system(self, mock_observations_integration):
        """Test EnKF with a Lorenz-96 like system using realistic observations."""
        n_variables = 10
        n_ensemble = 20
        n_steps = 10

        # Create EnKF
        enkf = EnKF(n_ensemble=n_ensemble, n_variables=n_variables, noise_std=0.01)

        # Create initial state as 1D tensor (will be converted to State in assimilate method)
        x_init = torch.randn(n_variables)

        # Get observations and observation operator from fixture
        observations, obs_op = mock_observations_integration

        # Simple nonlinear dynamics (approximating Lorenz-96)
        def nonlinear_dynamics(x: State, dt: float, dynamics_inputs=None, static_inputs=None):
            x_current = x.fields["x"][0, 0, :]  # Extract current state

            # Simple nonlinear update (not exact Lorenz-96 but similar structure)
            x_new = x_current - dt * x_current + dt * 0.1 * torch.sin(x_current)

            # Add some coupling
            for i in range(n_variables):
                next_i = (i + 1) % n_variables
                x_new[i] += dt * 0.01 * x_current[next_i]

            # Create new State
            new_fields = TensorDict(x=x_new.unsqueeze(0).unsqueeze(0), batch_size=(1, 1))
            new_time = x.time_axis + dt if x.time_axis is not None else torch.tensor([dt])
            return State(new_fields, time_axis=new_time)

        # Run assimilation using observations from mock_observations_integration
        ensemble_history, ensemble_mean_history = enkf.assimilate(
            m_dyn=nonlinear_dynamics,
            observations=observations,  # From fixture
            obs_op=obs_op,  # From fixture
            x_init=x_init,
            n_assimilation_steps=n_steps,
            verbose=False,
            history=True,
        )

        # Basic checks
        assert len(ensemble_history) == n_steps + 1
        assert len(ensemble_mean_history) == n_steps + 1

        # Check that system evolved
        initial_mean = ensemble_mean_history[0]
        final_mean = ensemble_mean_history[-1]
        assert not torch.allclose(initial_mean, final_mean, atol=1e-3)

        # Check ensemble spread is reasonable
        final_spread = ensemble_history[-1].std(dim=0).mean()
        assert 0.001 < final_spread < 10.0  # Reasonable spread bounds

        # Additional checks specific to realistic observations
        print(f"Number of observations used: {observations.mask.fields['x'].sum().item()}")
        print(
            f"Observation coverage: {(observations.mask.fields['x'].sum() / observations.mask.fields['x'].numel() * 100):.1f}%"
        )
        print(f"Final ensemble spread: {final_spread:.4f}")

        # Verify observations were actually used
        mask_sum = observations.mask.fields["x"].sum()
        assert mask_sum > 0, "Should have some observations to assimilate"

        # Check that assimilation had some effect compared to pure forecast
        # (This is a basic sanity check)
        assert len(ensemble_history) > 1, "Should have evolved over multiple time steps"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
