import torch
from da_tools.observation.data import FullStateObservationSet, MaskedStateObservationSet, ObservationSet
from da_tools.system.state import State
from torch import full_like


def naive_initialization(observations: ObservationSet) -> State:
    """A basic initialization where each variable takes the value of the closest observation in the future.

    Args:
        observations: a set of possibly noise observations
        mask: a binary mask indicating when observations are available
    """
    if isinstance(ObservationSet, FullStateObservationSet):
        return observations.state
    assert isinstance(
        observations, MaskedStateObservationSet
    ), f"naive initialization not supported for observations of type {type(observations)}"
    init = full_like(observations.state.fields, torch.nan)
    B, T = observations.state.fields.batch_size
    assert B == 1, "batching is not support by naive_initialization"
    with torch.no_grad():
        for key, mask in observations.mask.fields.items():
            init_vals, mask_vals, obs_vals = (
                init[key].squeeze(0),
                mask.squeeze(0),
                observations.state.fields[key].squeeze(0),
            )

            for t in range(T - 1, -1, -1):  # reverse order
                mask_t = mask_vals[t, :]
                init_vals[: t + 1, mask_t] = obs_vals[t : t + 1, mask_t]

            init[key] = init_vals.unsqueeze(0)

    init = init.detach().clone()  # to prevent sharing memory with observations, which should not change. necessary?
    return State(init, observations.state.time_axis)
