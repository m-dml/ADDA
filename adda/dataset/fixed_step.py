"""Windows measured in samples.

The series must have a constant time step.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class WindowSpec:
    """One window shape placed along a trajectory.

    Args:
        left: Steps before the anchor.
        right: Steps after the anchor.
        shift: Step between consecutive window starts.
        slices: Mapping of slice names to half-open ranges inside the window.
    """

    left: int
    right: int
    shift: int
    slices: dict[str, tuple[int, int]]

    def index_map(self, lengths: list[int]) -> torch.Tensor:
        """Rows are sequence index, start, and end.

        End is exclusive.
        """
        columns = []
        for i, n in enumerate(lengths):
            pos = torch.arange(self.left, n - self.right, self.shift)
            start = pos - self.left
            end = pos + self.right + 1
            seq = torch.full(pos.shape, i)
            columns.append(torch.stack([seq, start, end]))
        if not columns:
            return torch.zeros(3, 0, dtype=torch.long)
        return torch.cat(columns, dim=1).long()


def inference_window(a: int, b: int, shift: int) -> WindowSpec:
    """Window of a past steps and b future steps around the initial condition.

    The only slice is ic, covering the whole window.

    Args:
        a: Steps before the anchor.
        b: Steps after the anchor.
        shift: Step between consecutive window starts.
    """
    return WindowSpec(a, b, shift, {"ic": (0, a + b + 1)})


def strong_window(a: int, b: int, r: int, shift: int) -> WindowSpec:
    """Inference window plus a rollout of r steps from the initial condition.

    The window extends to whichever of b and r reaches farther. Slices are
    ic and rollout.

    Args:
        a: Steps before the anchor.
        b: Steps after the anchor.
        r: Steps in the rollout.
        shift: Step between consecutive window starts.
    """
    right = max(b, r)
    return WindowSpec(
        a,
        right,
        shift,
        {
            "ic": (0, a + b + 1),
            "rollout": (a, a + r + 1),
        },
    )


def weak_window(a1: int, a2: int, b1: int, b2: int, w: int, r: int, shift: int) -> WindowSpec:
    """Two initial conditions, w steps apart, plus a rollout of r steps.

    Each condition keeps its own past and future. The window covers whichever
    of those extents, and the rollout, reaches farthest. Slices are ic, ic2,
    and rollout.

    Args:
        a1: Steps before the first anchor.
        a2: Steps before the second anchor.
        b1: Steps after the first anchor.
        b2: Steps after the second anchor.
        w: Steps between the two anchors.
        r: Steps in the rollout.
        shift: Step between consecutive window starts.
    """
    left = max(a1, a2 - w)
    right = max(b1, r, w + b2)
    anchor = left
    second = anchor + w
    return WindowSpec(
        left,
        right,
        shift,
        {
            "ic1": (anchor - a1, anchor + b1 + 1),
            "ic2": (second - a2, second + b2 + 1),
            "rollout": (anchor, anchor + r + 1),
        },
    )
