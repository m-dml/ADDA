import torch
from da_tools.system.state import State
from tensordict import TensorDict


class EnKF:
    """Ensemble Kalman Filter implementation for data assimilation."""

    def __init__(self, n_ensemble, n_variables, forward_operator, noise_std=0.1):
        """Initialize the EnKF.

        Args:
            n_ensemble (int): Number of ensemble members
            n_variables (int): Number of state variables
            forward_operator: Model operator for forward integration
            noise_std (float): Standard deviation for ensemble perturbations
        """
        self.n_ensemble = n_ensemble
        self.n_variables = n_variables
        self.forward_operator = forward_operator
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
        ensemble_tensor = ensemble_tensor.unsqueeze(1) # Add time dimension
        ensemble_fields = TensorDict(
            x=ensemble_tensor,
            batch_size=(self.n_ensemble, 1),
        )
        self.ensemble = State(ensemble_fields, time_axis=time_axis)
        return self.ensemble

    def forecast_step(self, dt, time_axis):
        """Forecast all ensemble members one time step forward.

        Args:
            dt (float): Time step
            time_axis (torch.Tensor or float): Current time
        """
        forecasted_ensemble = []

        for i in range(self.n_ensemble):
            # Extract the i-th ensemble member from State object
            # self.ensemble.fields['x'] shape: (n_ensemble, 1, n_variables)
            member_state = self.ensemble.fields['x'][i, -1, :]  # Shape: (n_variables,)
            
            # Forward integrate this ensemble member
            forecasted = self.forward_operator.integrate(
                time=torch.arange(2) * dt, 
                state=member_state.unsqueeze(0)  # Add batch dimension for L96Simulator
            )[:, 1].squeeze()  # Take second time step and remove batch dim

            forecasted_ensemble.append(forecasted)

        # Update self.ensemble as a State object
        # Stack forecasted members: shape (n_ensemble, n_variables)
        forecasted_tensor = torch.stack(forecasted_ensemble)
        
        # Create new State object with forecasted ensemble
        # Shape: (n_ensemble, 1, n_variables) - batch, time, variables
        forecasted_tensor = forecasted_tensor.unsqueeze(1)  # Add time dimension
        
        # Build up time_axis gradually: extend the 1D tensor with new time step
        if self.ensemble.time_axis is not None:
            if isinstance(self.ensemble.time_axis, torch.Tensor):
                if len(self.ensemble.time_axis) == 1:
                    # If current time_axis has only one element, get its value
                    current_time = self.ensemble.time_axis[0]
                else:
                    # If multiple elements, take the last one
                    current_time = self.ensemble.time_axis[-1]
                
                # Extend time_axis: concatenate the new time step
                new_time = current_time + dt
                new_time_axis = torch.cat([self.ensemble.time_axis, torch.tensor([new_time])])
            else:
                # Convert scalar to tensor and extend
                current_time = torch.tensor([self.ensemble.time_axis])
                new_time = current_time[0] + dt
                new_time_axis = torch.cat([current_time, torch.tensor([new_time])])
        else:
            # Initialize time_axis if it doesn't exist
            if isinstance(time_axis, torch.Tensor):
                if len(time_axis) > 0:
                    new_time_axis = torch.cat([time_axis[:1], torch.tensor([time_axis[0] + dt])])
                else:
                    new_time_axis = torch.tensor([0.0, dt])
            else:
                new_time_axis = torch.tensor([time_axis, time_axis + dt])

        # concat the current self.ensemble.fields['x'] with the new forecasted state along time dimension
        self.ensemble = State(torch.cat([self.ensemble.fields['x'], forecasted_tensor], dim=1), time_axis=new_time_axis)
        
        # Return forecasted ensemble as tensor for compatibility
        return forecasted_tensor.squeeze(1)  # Remove time dimension: (n_ensemble, n_variables)
    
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

    def analysis_step(self, H, observations, R, time_step_idx):
        """Perform the analysis (update) step using observations.

        Args:
            H (torch.Tensor): Observation matrix (n_obs x n_variables)
            observations (MaskedStateObservationSet): Observation object with state and mask
            R (torch.Tensor): Observation error covariance matrix (n_obs x n_obs)
            time_step_idx (int): Current time step index
        """
        if H.shape[0] == 0:  # No observations available
            return self.ensemble.fields['x'].squeeze(1)  # Return (n_ensemble, n_variables)

        # Extract observations from MaskedStateObservationSet
        # Get the mask for this time step
        mask_t = observations.mask.fields["x"][0, time_step_idx, :]  # shape: (n_variables,)

        # Extract observed values where mask is True
        obs_data = observations.state.fields["x"][0, time_step_idx, mask_t]  # shape: (n_obs,)

        # Convert ensemble State object to matrix form
        X = self.ensemble.fields['x'][:, -1, :].squeeze(1)  # Shape: (n_ensemble, n_variables)

        # Compute Kalman gain using the provided function
        K = self.compute_kalman_gain(X, H, R, no_B=True, no_inverse=True)  # Shape: (n_variables, n_obs)

        # Update each ensemble member
        updated_ensemble = []
        for i in range(self.n_ensemble):
            # Get current ensemble member
            current_member = self.ensemble.fields['x'][i, -1, :]  # Shape: (n_variables,)
            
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
        self.ensemble.fields['x'][:, -1, :] = updated_tensor
        
        # Return updated ensemble as tensor for compatibility
        return updated_tensor  # Shape: (n_ensemble, n_variables)

    def assimilate(self, H_list, observations, R_list, time_steps, dt):
        """Main EnKF assimilation loop.

        Args:
            H_list (list): List of observation matrices for each time step
            observations (MaskedStateObservationSet): Observation object with state and mask
            R_list (list): List of observation error covariance matrices
            time_steps (int): Number of assimilation time steps
            dt (float): Time step size

        Returns:
            ensemble_history (list): History of ensemble states
            ensemble_mean_history (list): History of ensemble means
        """
        ensemble_history = []
        ensemble_mean_history = []

        # Store initial ensemble - extract from State object
        current_ensemble = self.ensemble.fields['x'][:, -1, :].squeeze(1)  # Shape: (n_ensemble, n_variables)
        ensemble_history.append(current_ensemble.clone())
        ensemble_mean_history.append(current_ensemble.mean(dim=0))

        for t in range(min(time_steps, len(H_list))):
            print(f"Assimilation step {t+1}/{time_steps}")

            # Forecast step
            if t > 0:  # Skip forecast for first step (already initialized)
                self.forecast_step(dt, t * dt)

            # Analysis step (if observations are available)
            if len(H_list[t]) > 0:
                # Create appropriate R matrix for this time step
                n_obs_t = H_list[t].shape[0]
                if len(R_list) > t and R_list[t].shape[0] == n_obs_t:
                    R_t = R_list[t]
                else:
                    # Default diagonal R matrix
                    R_t = torch.eye(n_obs_t)

                self.analysis_step(H_list[t], observations, R_t, t)

            # Store results - extract from State object
            current_ensemble = self.ensemble.fields['x'][:, -1, :].squeeze(1)  # Shape: (n_ensemble, n_variables)
            ensemble_history.append(current_ensemble.clone())
            ensemble_mean_history.append(current_ensemble.mean(dim=0))

        return ensemble_history, ensemble_mean_history

    def get_ensemble_statistics(self):
        """Compute ensemble statistics.

        Returns:
            dict: Dictionary containing ensemble mean, std, and individual members
        """
        if self.ensemble is None:
            return None

        # Extract ensemble matrix from State object
        # Get the last time step: shape (n_ensemble, n_variables)
        ensemble_matrix = self.ensemble.fields['x'][:, -1, :]
        
        return {
            "mean": ensemble_matrix.mean(dim=0),  # Mean across ensemble members
            "std": ensemble_matrix.std(dim=0),    # Std across ensemble members  
            "members": ensemble_matrix,           # Individual ensemble members
            "spread": ensemble_matrix.std(dim=0).mean(),  # Average spread across variables
            "full_history": self.ensemble.fields['x'],    # Full ensemble history
            "time_axis": self.ensemble.time_axis,         # Time axis
            "n_time_steps": self.ensemble.fields['x'].shape[1],  # Number of time steps
        }
