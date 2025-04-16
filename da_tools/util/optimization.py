from typing import Callable

import torch
from da_tools.util.typing import State
from tensordict import TensorDict
from torch import Tensor


def optimize(
    f: Callable, 
    x: State, 
    optimizer,
    optimizer_pars: dict, 
    n_steps: int,
    verbose: int = 0):
    """

    Args:
        f (Callable): function to be minimized
        x (State): initial estimate of inputs, Tensor or TensorDict
        optimizer: class of pytorch optimizer
        optimizer_pars: dict of optimizer parameters
        n_steps: number of optimizer steps

    Returns:
        x: optimized inputs to f

    """
    if isinstance(x, TensorDict):
        inputs = [v for v in x.values() if isinstance(v, Tensor)]
    else:
        assert isinstance(x, torch.Tensor)
        inputs = [x]

    optimizer = optimizer(
        params=inputs,
        **optimizer_pars,
    )

    for i_opt in range(n_steps):

        def closure():
            """Closure function that updates and zeros gradients as needed. used by LBFGS which sometimes, but not
            always needs gradients.

            Returns: None
            """
            loss = f(x)
            if torch.is_grad_enabled():
                optimizer.zero_grad()
            if loss.requires_grad:
                loss.backward()
            if verbose > 0:
                print(f"iteration {i_opt}: loss = {loss}")
            return loss

        optimizer.step(closure)

    return x
