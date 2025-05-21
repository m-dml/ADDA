from typing import List

import torch
from coda.datamodule.inference import InferenceDataset1D
from da_tools.observation.operators import MaskedIidGaussianObsOp, ObservationOperator
from da_tools.util.typing import ObservationSet
from tensordict import MemoryMappedTensor


def prepare_pseudo_observations(
    simulation: torch.Tensor,
    obs_operators: List[ObservationOperator],
    use_memory_mapping: bool,
):
    """Generate pseudo-observations from simulation data using observational operators.

    Args:
        simulation (torch.Tensor): observed variable data
        obs_operators (List[ObservationOperator]): list of observation operators for each time-point
        use_memory_mapping (bool): whether to use memory mapping
    """
    observations = torch.zeros_like(simulation, dtype=simulation.dtype)
    mask = []
    for i, obs_op in enumerate(obs_operators):
        assert isinstance(obs_op, MaskedIidGaussianObsOp), "currently only supports MaskedIidGaussianObsOp"
        the_mask = obs_op.mask
        observations[i][the_mask] = obs_op.sample(simulation[i][the_mask])
        mask.append(the_mask)
    mask = torch.cat(mask, dim=0)

    if use_memory_mapping:
        observations = MemoryMappedTensor.from_tensor(observations)
        mask = MemoryMappedTensor.from_tensor(mask)

    return observations, mask


def coda_sliding_inference(
    model: torch.nn.Module,
    observations: ObservationSet,
    obs_operators: List[ObservationOperator],
    window_size: int,
    drop_edge_samples: bool = True,
):
    """Inference of trained data assimilation network.

    Args:
        model (torch.Tensor): trained data assimilation network
        observations (ObservationSet): observation set
        obs_operators (List[ObservationOperator]): observation operators for each time-point
        window_size (int): number of time-points taken from the past or future to draw a sample
        drop_edge_samples (bool): whether to drop edge samples where there is not enough data for a sample
            Defaults to True
    """
    observations, mask = prepare_pseudo_observations(simulation=observations, obs_operators=obs_operators)
    dataset = InferenceDataset1D(observations, mask, window_size, drop_edge_samples)
    analysis = []
    with torch.no_grad():
        for sample in dataset:
            state = model.forward(sample)
            analysis.append(state)
    analysis = torch.stack(analysis, dim=0)
    return analysis
