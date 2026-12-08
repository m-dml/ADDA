"""One trajectory of observations, an operator, and optional inputs."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from adda.dataset.fixed_step import WindowSpec

from adda.observation.data import ObservationSet
from adda.observation.operators import ObservationOperator
from adda.system.state import State
from adda.util.batch import concat


if TYPE_CHECKING:
    from adda.dataset.fixed_step import WindowSpec


@dataclass
class Series:
    """One trajectory: observations, operator, and optional inputs.

    Attributes in _batch_attrs are concatenated on the batch axis. Attributes in
    _time_invariant are copied through a time slice unchanged.
    """

    observation: ObservationSet
    operator: ObservationOperator
    ground_truth: Optional[State] = None
    dynamic_input: Optional[State] = None
    static_input: Optional[State] = None

    _batch_attrs = ("observation", "operator", "ground_truth", "dynamic_input", "static_input")
    _time_invariant = ("static_input",)

    def __post_init__(self) -> None:
        self.spec: Optional["WindowSpec"] = None


def collate_series(batch: List[Series]) -> Series:
    """Concatenate windowed series along the batch axis."""
    return concat(batch, 0)
