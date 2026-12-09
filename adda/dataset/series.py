"""One trajectory of observations, an operator, and optional inputs."""

from dataclasses import dataclass
from typing import List, Optional, Union

from adda.dataset.fixed_step import WindowSpec
from adda.observation.data import ObservationSet
from adda.observation.operators import ObservationOperator
from adda.system.state import State
from adda.util.batch import concat, slice_time, time_length
from torch.utils.data import Dataset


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


class FixedStepWindowDataset(Dataset):
    """Yield one window of a Series per item.

    left, right, and shift are sample counts, so the series must have a constant time step. A list of Series is for
    trajectories of different lengths. Equal-length trajectories stay in one Series and use its batch axis.
    """

    def __init__(self, spec: WindowSpec, series: Union[Series, List[Series]]):
        self.spec = spec
        self.series = series if isinstance(series, list) else [series]
        self.index = spec.index_map([time_length(item) for item in self.series])

    def __len__(self) -> int:
        return int(self.index.shape[1])

    def __getitem__(self, i: int) -> Series:
        seq, start, end = (int(v) for v in self.index[:, i])
        window = slice_time(self.series[seq], start, end)
        window.spec = self.spec
        return window


def collate_series(batch: List[Series]) -> Series:
    """Concatenate windowed series along the batch axis."""
    return concat(batch, 0)
