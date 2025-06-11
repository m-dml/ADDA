import torch


def naive_initialization(observations, mask):
    """A basic initialization where each variable takes the value of the closest observation in the future.

    Args:
        observations: a set of possibly noise observations
        mask: a binary mask indicating when observations are available
    """
    init = torch.zeros(1, mask.shape[0], mask.shape[1])
    with torch.no_grad():
        for time in range(mask.shape[0] - 1, -1, -1):
            dims = torch.where(mask[time, :] == 1)[0]
            for i in range(len(dims)):
                init[0, : time + 1, dims[i].item()] = observations[time * (len(observations) // mask.shape[0]) + i]
    return init
