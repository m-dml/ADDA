"""Datasets of observation series for data assimilation."""

<<<<<<< HEAD
from adda.dataset.fixed_step import FixedStepWindowDataset, inference_window, strong_window, weak_window, WindowSpec
from adda.dataset.series import collate_series, Series
=======
from adda.dataset.fixed_step import inference_window, strong_window, weak_window, WindowSpec
from adda.dataset.series import collate_series, FixedStepWindowDataset, Series
>>>>>>> 88181bc (new asserts, optimized concat util)

__all__ = [
    "FixedStepWindowDataset",
    "Series",
    "WindowSpec",
    "collate_series",
    "inference_window",
    "strong_window",
    "weak_window",
]
