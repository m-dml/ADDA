"""Datasets of observation series for data assimilation."""

from adda.dataset.fixed_step import (
    FixedStepWindowDataset,
    WindowSpec,
    inference_window,
    strong_window,
    weak_window,
)
from adda.dataset.series import Series, collate_series

__all__ = [
    "FixedStepWindowDataset",
    "Series",
    "WindowSpec",
    "collate_series",
    "inference_window",
    "strong_window",
    "weak_window",
]
