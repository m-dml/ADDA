from typing import Callable

import torch
from da_tools.util.typing import State
from tensordict import TensorDict
from torch import Tensor


def optimize(f: Callable, x: State, optimizer_pars, verbose=0):
    """

    Args:
        f (Callable): function to be minimized
        x (State): initial estimate of inputs, Tensor or TensorDict
        optimizer_pars: dict of optimizer parameters

    Returns:
        x: optimized inputs to f

    """
    if isinstance(x, TensorDict):
        inputs = [v for v in x.values() if isinstance(v, Tensor)]
    else:
        assert isinstance(x, torch.Tensor)
        inputs = [x]

    optimizer = torch.optim.LBFGS(
        params=inputs,
        lr=optimizer_pars["lr"],
        max_iter=optimizer_pars["max_iter"],
        max_eval=optimizer_pars["max_eval"],
        tolerance_grad=optimizer_pars["tolerance_grad"],
        tolerance_change=optimizer_pars["tolerance_change"],
        history_size=optimizer_pars["history_size"],
        line_search_fn="strong_wolfe",
    )

    for i_opt in range(optimizer_pars["n_steps"]):
        if verbose > 0:
            print(f"iteration {i_opt}")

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
            return loss

        optimizer.step(closure)

    return x
