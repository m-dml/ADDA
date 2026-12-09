import unittest
from unittest import TestCase

import torch
from adda.observation.data import MaskedStateObservationSet
from adda.observation.operators import MaskedIidGaussianObsOp
from adda.system.state import State
from adda.util.batch import concat, split


class TestBatching(TestCase):
    def _state(self, batch, time):
        values = torch.arange(batch * time, dtype=torch.float32).reshape(batch, time, 1)
        return State(values, time_axis=torch.arange(time, dtype=torch.float32))

    def test_state_roundtrip_on_batch_dim(self):
        state = self._state(2, 3)
        parts = split(state, 0)
        self.assertEqual(len(parts), 2)
        self.assertEqual(tuple(parts[0].fields.batch_size), (1, 3))
        self.assertTrue(torch.equal(parts[0].time_axis, state.time_axis))
        restored = concat(parts, 0)
        self.assertTrue(torch.equal(restored.fields["x"], state.fields["x"]))
        self.assertTrue(torch.equal(restored.time_axis, state.time_axis))

    def test_state_roundtrip_on_time_dim(self):
        state = self._state(2, 3)
        parts = split(state, 1)
        self.assertEqual(len(parts), 3)
        self.assertEqual(tuple(parts[1].fields.batch_size), (2, 1))
        self.assertTrue(torch.equal(parts[1].time_axis, state.time_axis[1:2]))
        restored = concat(parts, 1)
        self.assertTrue(torch.equal(restored.fields["x"], state.fields["x"]))
        self.assertTrue(torch.equal(restored.time_axis, state.time_axis))

    def test_masked_observation_set_and_operator_roundtrip(self):
        state = self._state(2, 3)
        mask = State(torch.ones(2, 3, 1, dtype=torch.bool), time_axis=state.time_axis)
        sigma = State(torch.ones(2, 3, 1), time_axis=state.time_axis)
        obs = MaskedStateObservationSet(state, mask)
        op = MaskedIidGaussianObsOp(mask, sigma)

        obs_parts = split(obs, 0)
        self.assertTrue(torch.equal(obs_parts[0].time_axis, obs.time_axis))
        restored_obs = concat(obs_parts, 0)
        self.assertTrue(torch.equal(restored_obs.state.fields["x"], obs.state.fields["x"]))
        self.assertTrue(torch.equal(restored_obs.mask.fields["x"], obs.mask.fields["x"]))

        op_parts = split(op, 1)
        self.assertTrue(torch.equal(op_parts[0].time_axis, op.time_axis[0:1]))
        restored_op = concat(op_parts, 1)
        self.assertTrue(torch.equal(restored_op.mask.fields["x"], op.mask.fields["x"]))
        self.assertTrue(torch.equal(restored_op.sigma.fields["x"], op.sigma.fields["x"]))

    def test_split_rejects_object_without_batch_attrs(self):
        with self.assertRaises(TypeError):
            split(object(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
