import unittest
from unittest import TestCase

import torch
from adda.dataset import FixedStepWindowDataset, inference_window, Series, strong_window, weak_window
from adda.observation.data import MaskedStateObservationSet
from adda.observation.operators import MaskedIidGaussianObsOp
from adda.system.state import State


def series_of_length(n: int) -> tuple[torch.Tensor, Series]:
    idx = torch.arange(1, n + 1)
    state = State(idx.view(1, -1, 1), time_axis=idx.clone())
    mask = State(torch.ones(1, n, 1, dtype=torch.bool), time_axis=idx.clone())
    sigma = State(torch.ones(1, n, 1), time_axis=idx.clone())
    static = State(torch.zeros(1, 1, 1), time_axis=torch.zeros(1))
    series = Series(
        observation=MaskedStateObservationSet(state, mask),
        operator=MaskedIidGaussianObsOp(mask, sigma),
        ground_truth=state,
        static_input=static,
    )
    return idx, series


class TestDataset(TestCase):
    def assert_dataset_slices(self, spec, idx, series):
        dataset = FixedStepWindowDataset(spec, series)
        window_len = spec.left + spec.right + 1
        self.assertGreater(len(dataset), 0)
        for i in range(len(dataset)):
            seq, start, end = (int(v) for v in dataset.index[:, i])
            window = dataset[i]
            time = window.ground_truth.time_axis
            self.assertEqual(seq, 0)
            self.assertEqual(end - start, window_len)
            self.assertTrue(torch.equal(time, idx[start:end]))
            for name, (s0, s1) in spec.slices.items():
                piece = time[s0:s1]
                self.assertEqual(piece.numel(), s1 - s0, name)
                self.assertTrue(torch.equal(piece, idx[start + s0 : start + s1]), name)
            self.assertIs(window.static_input, series.static_input)

    def test_inference(self):
        idx, series = series_of_length(40)
        for a, b in ((2, 5), (5, 2), (0, 0), (4, 4)):
            with self.subTest(a=a, b=b):
                spec = inference_window(a, b, shift=1)
                self.assertEqual(spec.slices["ic"], (0, a + b + 1))
                self.assert_dataset_slices(spec, idx, series)

    def test_strong(self):
        idx, series = series_of_length(40)
        for a, b, r in ((3, 6, 2), (3, 2, 6), (3, 4, 4), (0, 0, 5), (5, 0, 0)):
            with self.subTest(a=a, b=b, r=r):
                spec = strong_window(a, b, r, shift=1)
                self.assertEqual(spec.slices["ic"], (0, a + b + 1))
                self.assertEqual(spec.slices["rollout"], (a, a + r + 1))
                self.assert_dataset_slices(spec, idx, series)
                window = FixedStepWindowDataset(spec, series)[0]
                time = window.ground_truth.time_axis
                if b >= r:
                    self.assertEqual(int(time[spec.slices["ic"][1] - 1]), int(time[-1]))
                if r >= b:
                    self.assertEqual(int(time[spec.slices["rollout"][1] - 1]), int(time[-1]))

    def test_weak(self):
        idx, series = series_of_length(40)
        cases = (
            dict(a1=5, a2=2, b1=6, b2=1, w=3, r=2),
            dict(a1=5, a2=2, b1=1, b2=1, w=3, r=8),
            dict(a1=5, a2=2, b1=1, b2=4, w=3, r=2),
            dict(a1=1, a2=6, b1=6, b2=1, w=3, r=2),
            dict(a1=1, a2=6, b1=1, b2=1, w=3, r=8),
            dict(a1=1, a2=6, b1=1, b2=4, w=3, r=2),
            dict(a1=4, a2=4, b1=3, b2=3, w=0, r=3),
        )
        for case in cases:
            with self.subTest(**case):
                spec = weak_window(**case, shift=1)
                a1, a2, b1, b2, w, r = (case[k] for k in ("a1", "a2", "b1", "b2", "w", "r"))
                anchor = spec.left
                second = anchor + w
                self.assertEqual(spec.slices["ic1"], (anchor - a1, anchor + b1 + 1))
                self.assertEqual(spec.slices["ic2"], (second - a2, second + b2 + 1))
                self.assertEqual(spec.slices["rollout"], (anchor, anchor + r + 1))
                self.assert_dataset_slices(spec, idx, series)
                time = FixedStepWindowDataset(spec, series)[0].ground_truth.time_axis
                ic0, ic1 = spec.slices["ic1"]
                ic2_0, ic2_1 = spec.slices["ic2"]
                roll0, roll1 = spec.slices["rollout"]
                self.assertEqual(int(time[ic0:ic1][a1]), int(time[anchor]))
                self.assertEqual(int(time[ic2_0:ic2_1][a2]), int(time[second]))
                self.assertEqual(int(time[roll0]), int(time[anchor]))
                if a1 >= a2 - w:
                    self.assertEqual(ic0, 0)
                if a2 - w >= a1:
                    self.assertEqual(ic2_0, 0)
                if b1 >= max(r, w + b2):
                    self.assertEqual(ic1, time.numel())
                if r >= max(b1, w + b2):
                    self.assertEqual(roll1, time.numel())
                if w + b2 >= max(b1, r):
                    self.assertEqual(ic2_1, time.numel())


if __name__ == "__main__":
    unittest.main(verbosity=2)
