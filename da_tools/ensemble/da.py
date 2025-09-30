from typing import Callable, Union
from da_tools.ensemble.enkf import EnKF
from da_tools.observation.data import ObservationSet
from da_tools.probability.distributions import Distribution
from da_tools.system.state import State
from tensordict import TensorDict
import matplotlib.pyplot as plt

def ensemble_assimilate(
        m_dyn: Callable,
        observations: ObservationSet,
        obs_op: ObservationSet,
        ensemble_obj: Union[EnKF],
        x_init: State = None,
        dynamics_inputs: State = None,
        static_inputs: State = None,
        background_prior: Distribution = None,
        n_assimilation_steps: int = 10,
        verbose: bool = False,
        history: bool = False) -> tuple:
    """
    Perform ensemble Kalman filter data assimilation using EnKF.assimilate() method.
    
    This function is a wrapper around the EnKF.assimilate() method for backwards compatibility
    and consistent API design.
    
    Args:
        ensemble_obj (EnKF): EnKF object to perform assimilation
        m_dyn (Callable): Model dynamics function
        observations (ObservationSet): Set of observations to be assimilated
        obs_op (ObservationSet): Observation operator used to map between system states and observations
        x_init (State): Initial state for the ensemble mean
        dynamics_inputs (State): Extra inputs defined for each input state (e.g. TOA)
        static_inputs (State): Extra inputs that don't vary over time (e.g. bathymetry)
        background_prior (Distribution): Prior distribution on initial state. Default None.
        n_assimilation_steps (int): Number of assimilation time steps
        verbose (bool): If True, print detailed progress and diagnostic information
        history (bool): Whether to return full history or just final state
        
    Returns:
        tuple: If history=True: (ensemble_history, ensemble_mean_history)
               If history=False: (final_ensemble_state, final_ensemble_mean)
    """
    # Simply call the assimilate method of the EnKF object
    return ensemble_obj.assimilate(
        m_dyn=m_dyn,
        observations=observations,
        obs_op=obs_op,
        x_init=x_init,
        dynamics_inputs=dynamics_inputs,
        static_inputs=static_inputs,
        background_prior=background_prior,
        n_assimilation_steps=n_assimilation_steps,
        verbose=verbose,
        history=history
    )