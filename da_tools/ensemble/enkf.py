import torch

class EnKF:
    """
    Ensemble Kalman Filter implementation for data assimilation.
    """
    
    def __init__(self, n_ensemble, n_variables, forward_operator, noise_std=0.1):
        """
        Initialize the EnKF.
        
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
        """
        Initialize ensemble members with perturbations around initial state.
        
        Args:
            initial_state (torch.Tensor): Initial state vector
            ensemble_noise_std (float): Standard deviation for initial perturbations
        """
        self.ensemble = []
        for i in range(self.n_ensemble):
            noise_perturbation = torch.normal(
                mean=0.0, 
                std=ensemble_noise_std, 
                size=initial_state.shape
            )
            perturbed_initial = initial_state + noise_perturbation
            self.ensemble.append(perturbed_initial)
        
        return torch.stack(self.ensemble)
    
    def forecast_step(self, dt, time_axis):
        """
        Forecast all ensemble members one time step forward.
        
        Args:
            dt (float): Time step
            time_axis (torch.Tensor): Current time
        """
        forecasted_ensemble = []
        
        for i in range(self.n_ensemble):
            # Forward integrate each ensemble member
            forecasted = self.forward_operator.integrate(
                time=torch.arange(2) * dt,
                state=self.ensemble[i].unsqueeze(0)
            )[:, 1].squeeze()
            
            forecasted_ensemble.append(forecasted)
        
        self.ensemble = forecasted_ensemble
        return torch.stack(self.ensemble)
    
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
        """
        Perform the analysis (update) step using observations.
        
        Args:
            H (torch.Tensor): Observation matrix (n_obs x n_variables)
            observations (MaskedStateObservationSet): Observation object with state and mask
            R (torch.Tensor): Observation error covariance matrix (n_obs x n_obs)
            time_step_idx (int): Current time step index
        """
        if H.shape[0] == 0:  # No observations available
            return torch.stack(self.ensemble)
        
        # Extract observations from MaskedStateObservationSet
        # Get the mask for this time step
        mask_t = observations.mask.fields['x'][0, time_step_idx, :]  # shape: (n_variables,)
        
        # Extract observed values where mask is True
        obs_data = observations.state.fields['x'][0, time_step_idx, mask_t]  # shape: (n_obs,)
        
        # Convert ensemble to matrix form
        X = torch.stack(self.ensemble)  # Shape: (n_ensemble, n_variables)
        
        # Compute Kalman gain using the provided function
        K = self.compute_kalman_gain(X, H, R, no_B=True, no_inverse=True)  # Shape: (n_variables, n_obs)
        
        # Update each ensemble member
        updated_ensemble = []
        for i in range(self.n_ensemble):
            # Generate perturbed observations
            obs_noise = torch.normal(mean=0.0, std=torch.sqrt(torch.diag(R)))
            y_pert = obs_data + obs_noise
            
            # Compute innovation
            innovation = y_pert - H @ self.ensemble[i]  # Shape: (n_obs,)
            
            # Update ensemble member
            updated_member = self.ensemble[i] + K @ innovation
            updated_ensemble.append(updated_member)
        
        self.ensemble = updated_ensemble
        return torch.stack(self.ensemble)
    
    def assimilate(self, H_list, observations, R_list, time_steps, dt):
        """
        Main EnKF assimilation loop.
        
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
        
        # Store initial ensemble
        current_ensemble = torch.stack(self.ensemble)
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
                    R_t = torch.eye(n_obs_t) * (noise_amplitude ** 2)
                
                self.analysis_step(H_list[t], observations, R_t, t)
            
            # Store results
            current_ensemble = torch.stack(self.ensemble)
            ensemble_history.append(current_ensemble.clone())
            ensemble_mean_history.append(current_ensemble.mean(dim=0))
        
        return ensemble_history, ensemble_mean_history
    
    def get_ensemble_statistics(self):
        """
        Compute ensemble statistics.
        
        Returns:
            dict: Dictionary containing ensemble mean, std, and individual members
        """
        if self.ensemble is None:
            return None
        
        ensemble_matrix = torch.stack(self.ensemble)
        return {
            'mean': ensemble_matrix.mean(dim=0),
            'std': ensemble_matrix.std(dim=0),
            'members': ensemble_matrix,
            'spread': ensemble_matrix.std(dim=0).mean()
        }

# Example usage function
def enkf(true_initial_state, observations, obs_op, H, R, 
                      forward_operator, time_step, n_ensemble=10):
    """
    Run EnKF on Lorenz-96 system.
    
    Args:
        true_initial_state: True initial state
        observations: Observation data
        obs_op: Observation operator
        H: List of observation matrices
        R: Observation error covariance
        forward_operator: Lorenz-96 simulator
        time_step: Time step size
        n_ensemble: Number of ensemble members
    """
    
    # Initialize EnKF
    enkf = EnKF(
        n_ensemble=n_ensemble,
        n_variables=len(true_initial_state),
        forward_operator=forward_operator,
        noise_std=0.1
    )
    
    # Initialize ensemble
    ensemble_init = enkf.initialize_ensemble(true_initial_state, ensemble_noise_std=1.0)
    print(f"Initialized {n_ensemble} ensemble members")
    
    # Prepare observations
    n_time_steps = len(H)
    observations_list = []
    R_list = []
    
    for t in range(n_time_steps):
        if H[t].shape[0] > 0:
            # Extract observations at time t
            obs_mask = obs_op.mask.fields['x'][0, t, :]
            obs_data = observations.state.fields['x'][0, t, obs_mask]
            observations_list.append(obs_data)
            
            # Create R matrix for this time step
            n_obs_t = H[t].shape[0]
            R_t = torch.eye(n_obs_t) * (R[0, 0] if len(R) > 0 else 1.0)
            R_list.append(R_t)
        else:
            observations_list.append(torch.tensor([]))
            R_list.append(torch.tensor([]))
    
    # Run assimilation
    ensemble_history, ensemble_mean_history = enkf.assimilate(
        H_list=H,
        observations_list=observations_list,
        R_list=R_list,
        time_steps=min(50, n_time_steps),  # Limit for stability
        dt=time_step
    )
    
    return enkf, ensemble_history, ensemble_mean_history