from typing import Callable

import torch
from da_tools.observation.data import ObservationSet
from da_tools.probability.distributions import Distribution
from da_tools.system.state import State
from tensordict import TensorDict


class EnKF:
    """Ensemble Kalman Filter implementation for data assimilation."""

    def __init__(self, n_ensemble, n_variables, noise_std=0.1):
        """Initialize the EnKF.

        Args:
            n_ensemble (int): Number of ensemble members
            n_variables (int): Number of state variables
            noise_std (float): Standard deviation for ensemble perturbations
        """
        self.n_ensemble = n_ensemble
        self.n_variables = n_variables
        self.noise_std = noise_std
        self.ensemble = None

    def initialize_ensemble(self, initial_state, ensemble_noise_std=1.0):
        """Initialize ensemble members with perturbations around initial state.

        Args:
            initial_state (torch.Tensor or State): Initial state vector or State object
            ensemble_noise_std (float): Standard deviation for initial perturbations

        Returns:
            State: State object with batch dimension = n_ensemble
        """

        # Handle both tensor and State inputs
        if isinstance(initial_state, State):
            initial_tensor = initial_state.fields["x"].squeeze(0)  # Remove batch dimension if present
            time_axis = initial_state.time_axis
        else:
            initial_tensor = initial_state
            time_axis = torch.tensor([0.0])  # Default time axis if not provided
        self.ensemble = []
        for i in range(self.n_ensemble):
            noise_perturbation = torch.normal(mean=0.0, std=ensemble_noise_std, size=initial_tensor.shape)
            perturbed_initial = initial_tensor + noise_perturbation
            self.ensemble.append(perturbed_initial)
        # Stack ensemble memebers: shape (n_ensemble, n_variables)
        ensemble_tensor = torch.stack(self.ensemble)
        # Create State object with proper batch dimension
        # Shape: (n_ensemble, 1, n_variables) - batch, time, variables
        ensemble_tensor = ensemble_tensor.unsqueeze(1)  # Add time dimension
        ensemble_fields = TensorDict(
            x=ensemble_tensor,
            batch_size=(self.n_ensemble, 1),
        )
        self.ensemble = State(ensemble_fields, time_axis=time_axis)
        return self.ensemble

    @staticmethod
    def compute_kalman_gain(x, H, R, no_B=True, no_inverse=True):
        ensemble_size, state_dim = x.shape
        xp = x - x.mean(axis=0).reshape(1, state_dim)

        if no_B:  # B == x_T @ x
            """
            We want to compute (ignoring factor of ensemble_size - 1):
            1) HBHt = H @ Xt @ X @ Ht = (H @ Xt) @ (X @ Ht) = (X @ Ht).T @ (X @ Ht)
            2) BHt = Xt @ (X @ Ht)
            """

            xHt = xp @ H.T  # (N_ensembles, N_obs)
            HBHt = xHt.T @ xHt / (ensemble_size - 1)  # (N_obs, N_obs)
            BHt = xp.T @ xHt / (ensemble_size - 1)  # (state_dim, N_obs)
        else:
            B = xp.T @ xp  # (state_dim, state_dim)
            HBHt = H @ B @ H.T

        M = HBHt + R  # (N_obs, N_obs)
        if no_inverse:
            # K = torch.linalg.solve(M, BHt)  # (state_dim, N_obs)
            K = torch.linalg.solve(M.T, BHt.T).T
        else:
            K = B @ H.T @ torch.linalg.inv(M)

        return K

    def forecast_step(self, m_dyn, dt, dynamics_inputs=None, static_inputs=None):
        """Forecast all ensemble members one time step forward using m_dyn.

        Args:
            m_dyn (Callable): Model dynamics function that handles batched State objects
            dt (float): Time step
            dynamics_inputs (State): Dynamic inputs for the model
            static_inputs (State): Static inputs for the model
        """
        # Extract the current state (last time step) from all ensemble members
        # self.ensemble.fields['x'] shape: (n_ensemble, time_steps, n_variables)
        current_ensemble = self.ensemble.fields["x"][:, -1, :]  # Shape: (n_ensemble, n_variables)

        # Create State object with all ensemble members for the current time step
        # Shape: (n_ensemble, 1, n_variables) - batch, time, variables
        current_state_fields = TensorDict(
            x=current_ensemble.unsqueeze(1),  # Add time dimension: (n_ensemble, 1, n_variables)
            batch_size=(self.n_ensemble, 1),
        )

        last_time = self.ensemble.time_axis[-1:]
        current_state = State(current_state_fields, time_axis=last_time)

        # Use m_dyn to forecast all ensemble members at once
        try:
            forecasted_state = m_dyn(current_state, dt, dynamics_inputs, static_inputs)
            # Extract forecasted ensemble: (n_ensemble, 1, n_variables) -> (n_ensemble, n_variables)
            forecasted_ensemble = forecasted_state.fields["x"][:, -1, :]
            new_time = forecasted_state.time_axis
        except Exception as e:
            print(f"Warning: m_dyn failed: {e}")
            # Fallback: use current state (no forecast)
            forecasted_ensemble = current_ensemble
            new_time = last_time + dt

        # Update time axis
        new_time_axis = torch.cat([self.ensemble.time_axis, new_time])

        # Add forecasted state to ensemble history
        # Shape: (n_ensemble, 1, n_variables) to concatenate along time dimension
        forecasted_tensor = forecasted_ensemble.unsqueeze(1)

        # Concatenate with existing ensemble along time dimension
        updated_ensemble_fields = torch.cat([self.ensemble.fields["x"], forecasted_tensor], dim=1)

        # Update ensemble State object
        ensemble_fields = TensorDict(
            x=updated_ensemble_fields, batch_size=(self.n_ensemble, updated_ensemble_fields.shape[1])
        )

        self.ensemble = State(ensemble_fields, time_axis=new_time_axis)

        return forecasted_ensemble  # Return: (n_ensemble, n_variables)

    def analysis_step(self, H, observations, R, time_step_idx):
        """Perform the analysis (update) step using observations.

        Args:
            H (torch.Tensor): Observation matrix (n_obs x n_variables)
            observations (MaskedStateObservationSet): Observation object with state and mask
            R (torch.Tensor): Observation error covariance matrix (n_obs x n_obs)
            time_step_idx (int): Current time step index
        """
        if H.shape[0] == 0:  # No observations available
            return self.ensemble.fields["x"].squeeze(1)  # Return (n_ensemble, n_variables)

        # Extract observations from MaskedStateObservationSet
        # Get the mask for this time step
        mask_t = observations.mask.fields["x"][0, time_step_idx, :]  # shape: (n_variables,)

        # Extract observed values where mask is True
        obs_data = observations.state.fields["x"][0, time_step_idx, mask_t]  # shape: (n_obs,)

        # Convert ensemble State object to matrix form
        X = self.ensemble.fields["x"][:, -1, :].squeeze(1)  # Shape: (n_ensemble, n_variables)

        # Compute Kalman gain using the provided function
        K = self.compute_kalman_gain(X, H, R, no_B=True, no_inverse=True)  # Shape: (n_variables, n_obs)

        # Update each ensemble member
        updated_ensemble = []
        for i in range(self.n_ensemble):
            # Get current ensemble member
            current_member = self.ensemble.fields["x"][i, -1, :]  # Shape: (n_variables,)

            # Generate perturbed observations
            obs_noise = torch.normal(mean=0.0, std=torch.sqrt(torch.diag(R)))
            y_pert = obs_data + obs_noise

            # Compute innovation
            innovation = y_pert - H @ current_member  # Shape: (n_obs,)

            # Update ensemble member
            updated_member = current_member + K @ innovation
            updated_ensemble.append(updated_member)

        # Update self.ensemble as a State object
        # Stack updated members: shape (n_ensemble, n_variables)
        updated_tensor = torch.stack(updated_ensemble)

        # Update the last time step of self.ensemble.fields['x'] with updated_tensor
        self.ensemble.fields["x"][:, -1, :] = updated_tensor

        # Return updated ensemble as tensor for compatibility
        return updated_tensor  # Shape: (n_ensemble, n_variables)

    def assimilate(
        self,
        m_dyn: Callable,
        observations: ObservationSet,
        obs_op: ObservationSet,
        x_init: State = None,
        dynamics_inputs: State = None,
        static_inputs: State = None,
        background_prior: Distribution = None,
        verbose: bool = False,
    ) -> tuple:
        """Main EnKF assimilation method.

        Args:
            m_dyn (Callable): Model dynamics function
            observations (ObservationSet): Set of observations to be assimilated
            obs_op (ObservationSet): Observation operator used to map between system states and observations
            x_init (State): Initial state for the ensemble mean
            dynamics_inputs (State): Extra inputs defined for each input state (e.g. TOA)
            static_inputs (State): Extra inputs that don't vary over time (e.g. bathymetry)
            background_prior (Distribution): Prior distribution on initial state. Default None.
            verbose (bool): If True, print detailed progress and diagnostic information

        Returns:
            tuple: (ensemble_state, ensemble_mean) where:
                - ensemble_state (State): Full ensemble State object with history
                - ensemble_mean (torch.Tensor): Final ensemble mean vector
        """
        # get number of assimilation steps from observations
        observation_time_steps = len(observations.state.time_axis)

        # Initialize ensemble
        if x_init is None:
            raise ValueError("x_init must be provided to initialize the ensemble")

        if verbose:
            print(f"Initializing ensemble with {self.n_ensemble} members")
            print(f"Initial state shape: {x_init.shape}")

        self.initialize_ensemble(x_init, ensemble_noise_std=self.noise_std)

        # Get time step from observation operator - throw error if insufficient time steps
        if len(obs_op.time_axis) < 2:
            raise ValueError(
                f"Observation operator time_axis must have at least 2 time steps to compute dt, "
                f"but got {len(obs_op.time_axis)} time step(s). "
                f"Cannot determine time step for assimilation."
            )

        dt = obs_op.time_axis[1] - obs_op.time_axis[0]

        if verbose:
            print(f"Starting EnKF assimilation for {observation_time_steps} time steps with dt={dt:.4f}")
            print(f"Observation operator time axis length: {len(obs_op.time_axis)}")

        # Store initial ensemble state
        current_ensemble = self.ensemble.fields["x"][:, -1, :].squeeze(1)  # Shape: (n_ensemble, n_variables)

        if verbose:
            initial_spread = current_ensemble.std(dim=0).mean()
            print(f"Initial ensemble spread: {initial_spread:.4f}")

        for t in range(observation_time_steps):
            # Progress reporting based on verbose flag
            if verbose:
                print(f"=== Assimilation step {t+1}/{observation_time_steps} ===")
            elif t % 100 == 0 or t < 5:  # Reduced output when not verbose
                print(f"Assimilation step {t+1}/{observation_time_steps}")

            # Forecast step using m_dyn (except for first iteration)
            if t > 0:
                try:
                    if verbose:
                        print(f"  Performing forecast step with dt={dt:.4f}")

                    self.forecast_step(m_dyn, dt, dynamics_inputs, static_inputs)

                    if verbose:
                        forecast_ensemble = self.ensemble.fields["x"][:, -1, :].squeeze(1)
                        forecast_spread = forecast_ensemble.std(dim=0).mean()
                        print(f"  Forecast ensemble spread: {forecast_spread:.4f}")

                except Exception as e:
                    error_msg = f"Forecast step failed at t={t}: {e}"
                    if verbose:
                        print(f"  ERROR: {error_msg}")
                    else:
                        print(f"Warning: {error_msg}")
                    continue

            # Linearize observation operator at current time step to get H matrix
            try:
                if verbose:
                    print(f"  Linearizing observation operator at time index {t}")

                H_state = obs_op.linearize(idx_time=t)
                H_t = H_state.fields["x"][0, 0, :, :]  # Extract H matrix for time t. Shape: (n_obs, n_variables)

                if verbose:
                    print(f"  H matrix shape: {H_t.shape} (n_obs x n_variables)")

            except Exception as e:
                error_msg = f"Could not linearize observation operator at t={t}: {e}"
                if verbose:
                    print(f"  ERROR: {error_msg}")
                else:
                    print(f"Warning: {error_msg}")
                continue

            # Create observation error covariance matrix R_t
            if H_t.shape[0] > 0:  # Only if there are observations
                try:
                    if verbose:
                        print("  Creating observation error covariance matrix R")

                    # Get the mask for this time step to identify observed variables
                    mask_t = observations.mask.fields["x"][0, t, :]  # Shape: (n_variables,)

                    # Extract sigma values only at observed locations
                    sigma_obs = obs_op.sigma.fields["x"][0, t, mask_t]  # Shape: (n_obs,)

                    # Create diagonal R matrix with variances (sigma^2) at observed locations only
                    R_t = torch.diag(sigma_obs**2)  # Shape: (n_obs, n_obs)

                    if verbose:
                        print(f"  R matrix shape: {R_t.shape}")
                        print(f"  Observation error std range: [{sigma_obs.min():.4f}, {sigma_obs.max():.4f}]")

                except Exception as e:
                    error_msg = f"Could not create R matrix at t={t}: {e}"
                    if verbose:
                        print(f"  WARNING: {error_msg}, using default R")
                    else:
                        print(f"Warning: {error_msg}")

                    # Use default R matrix
                    n_obs = H_t.shape[0]
                    R_t = torch.eye(n_obs)

                    if verbose:
                        print(f"  Using default identity R matrix: {R_t.shape}")
            else:
                # No observations - create empty R matrix
                R_t = torch.zeros(0, 0)
                if verbose:
                    print("  No observations available, empty R matrix")

            # Analysis step (if observations are available)
            if H_t.shape[0] > 0:
                try:
                    if verbose:
                        print(f"  Performing analysis step with {H_t.shape[0]} observations")
                    else:
                        if t < 5 or t % 100 == 0:
                            print(f"  Step {t+1}: Assimilating {H_t.shape[0]} observations")

                    # Store pre-analysis ensemble for diagnostics
                    if verbose:
                        pre_analysis_ensemble = self.ensemble.fields["x"][:, -1, :].squeeze(1)
                        pre_analysis_spread = pre_analysis_ensemble.std(dim=0).mean()

                    self.analysis_step(H_t, observations, R_t, t)

                    if verbose:
                        post_analysis_ensemble = self.ensemble.fields["x"][:, -1, :].squeeze(1)
                        post_analysis_spread = post_analysis_ensemble.std(dim=0).mean()
                        print(f"  Analysis complete. Spread: {pre_analysis_spread:.4f} -> {post_analysis_spread:.4f}")

                except Exception as e:
                    error_msg = f"Analysis step failed at t={t}: {e}"
                    if verbose:
                        print(f"  ERROR: {error_msg}")
                    else:
                        print(f"Warning: {error_msg}")
            else:
                if verbose:
                    print("  No observations available, skipping analysis step")
                else:
                    if t < 5 or t % 100 == 0:
                        print(f"  Step {t+1}: No observations available, using forecast only")

            # Update current ensemble state
            current_ensemble = self.ensemble.fields["x"][:, -1, :].squeeze(1)  # Shape: (n_ensemble, n_variables)

            if verbose:
                current_spread = current_ensemble.std(dim=0).mean()
                ensemble_mean = current_ensemble.mean(dim=0)
                print(f"  Step {t+1} complete. Current spread: {current_spread:.4f}")
                print(f"  Ensemble mean range: [{ensemble_mean.min():.4f}, {ensemble_mean.max():.4f}]")
                print("")  # Empty line for readability

        # Final summary
        final_spread = current_ensemble.std(dim=0).mean()
        print(f"EnKF assimilation completed! Final ensemble spread: {final_spread:.4f}")

        if verbose:
            final_mean = current_ensemble.mean(dim=0)
            print("Final ensemble statistics:")
            print(f"  Number of members: {self.n_ensemble}")
            print(f"  State dimension: {self.n_variables}")
            print(f"  Final spread: {final_spread:.4f}")
            print(f"  Final mean range: [{final_mean.min():.4f}, {final_mean.max():.4f}]")

        return self.ensemble

    def get_ensemble_statistics(self):
        """Compute ensemble statistics.

        Returns:
            dict: Dictionary containing ensemble mean, std, and individual members
        """
        if self.ensemble is None:
            return None

        # Extract ensemble matrix from State object
        # Get the last time step: shape (n_ensemble, n_variables)
        ensemble_matrix = self.ensemble.fields["x"][:, -1, :]

        return {
            "mean": ensemble_matrix.mean(dim=0),  # Mean across ensemble members
            "std": ensemble_matrix.std(dim=0),  # Std across ensemble members
            "members": ensemble_matrix,  # Individual ensemble members
            "spread": ensemble_matrix.std(dim=0).mean(),  # Average spread across variables
            "full_history": self.ensemble.fields["x"],  # Full ensemble history
            "time_axis": self.ensemble.time_axis,  # Time axis
            "n_time_steps": self.ensemble.fields["x"].shape[1],  # Number of time steps
        }


def enkf(
    m_dyn: Callable,
    observations: ObservationSet,
    obs_op: ObservationSet,
    x_init: State = None,
    dynamics_inputs: State = None,
    static_inputs: State = None,
    n_ensemble: int = 20,
    noise_std: float = 0.1,
    background_prior: Distribution = None,
    verbose: bool = False,
) -> tuple:
    """Perform ensemble Kalman filter data assimilation using EnKF.assimilate() method.

    This function is a wrapper around the EnKF.assimilate() method for backwards compatibility
    and consistent API design.

    Args:
        m_dyn (Callable): Model dynamics function
        observations (ObservationSet): Set of observations to be assimilated
        obs_op (ObservationSet): Observation operator used to map between system states and observations
        x_init (State): Initial state for the ensemble mean
        dynamics_inputs (State): Extra inputs defined for each input state (e.g. TOA)
        n_ensemble (int): Number of ensemble members
        noise_std (float): Standard deviation for ensemble perturbations
        static_inputs (State): Extra inputs that don't vary over time (e.g. bathymetry)
        background_prior (Distribution): Prior distribution on initial state. Default None.
        verbose (bool): If True, print detailed progress and diagnostic information

    Returns:
    """
    # Simply call the assimilate method of the EnKF object
    enkf_obj = EnKF(n_ensemble=n_ensemble, n_variables=x_init.shape[-1], noise_std=noise_std)
    return enkf_obj.assimilate(
        m_dyn=m_dyn,
        observations=observations,
        obs_op=obs_op,
        x_init=x_init,
        dynamics_inputs=dynamics_inputs,
        static_inputs=static_inputs,
        background_prior=background_prior,
        verbose=verbose,
    )
