"""Datasets of observation series for data assimilation."""

from adda.dataset.fixed_step import inference_window, strong_window, weak_window, WindowSpec
from adda.dataset.series import collate_series, FixedStepWindowDataset, Series

__all__ = [
    "FixedStepWindowDataset",
    "Series",
    "WindowSpec",
    "collate_series",
    "inference_window",
    "strong_window",
    "weak_window",
]
