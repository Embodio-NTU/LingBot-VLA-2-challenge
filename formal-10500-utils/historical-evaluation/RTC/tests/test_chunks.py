import unittest
from types import SimpleNamespace

import numpy as np
import torch

from RTC.chunks import ChunkState, align_remaining, block_hash, crossfade


class ChunkTests(unittest.TestCase):
    def setUp(self):
        self.old = torch.arange(150, dtype=torch.float32).reshape(50, 3)
        self.codec = SimpleNamespace(norm_hash='norm', normalize=lambda x: torch.as_tensor(x).clone())

    def test_actual_executed_alignment_all_edges(self):
        for e in (1, 10, 20, 35, 49, 50):
            y, length = align_remaining(self.old, e)
            self.assertEqual(length, 50-e)
            self.assertTrue(torch.equal(y[:length], self.old[e:]))
            self.assertTrue(torch.equal(y[length:], torch.zeros_like(y[length:])))
        for e in (0, 51, None, 1., True):
            self.assertRaises(ValueError, align_remaining, self.old, e)

    def test_crossfade_uses_overlap_only_and_preserves_padding(self):
        new = torch.full((50, 3), -1.)
        y, length = align_remaining(self.old, 20)
        result = crossfade(new, y, length, torch.tensor([True, False, True]))
        self.assertTrue(torch.equal(result[0, [0, 2]], y[0, [0, 2]]))
        self.assertTrue(torch.equal(result[29:], new[29:]))
        self.assertTrue(torch.equal(result[:, 1], new[:, 1]))
        r = crossfade(new, y, 1, torch.ones(3, dtype=torch.bool))
        self.assertTrue(torch.equal(r[0], y[0]))

    def test_lifecycle_stale_duplicate_reset_and_independent_sessions(self):
        a, b = ChunkState(self.codec), ChunkState(self.codec)
        self.assertEqual(a.feedback(), (None, 0))
        info = a.issue(self.old.numpy())
        self.assertRaises(ValueError, a.issue, self.old.numpy())
        self.assertEqual(b.feedback(), (None, 0))
        for key in ('block_id', 'norm_sha256', 'sent_sha256'):
            bad = dict(info, executed=20)
            bad[key] = 'bad'
            self.assertRaises(ValueError, a.feedback, **bad)
        y, length = a.feedback(executed=20, **info)
        self.assertTrue(torch.equal(y[:length], self.old[20:]))
        self.assertRaises(ValueError, a.feedback, executed=20, **info)
        a.issue(self.old.numpy()+1)
        a.reset()
        self.assertEqual(a.feedback(), (None, 0))
        self.assertIsNone(a.previous_physical)

    def test_cache_copies_final_fused_block_and_hash(self):
        block = np.ones((50, 3), dtype=np.float32)
        a = ChunkState(self.codec)
        info = a.issue(block)
        block[:] = 0
        self.assertTrue(torch.equal(a.previous, torch.ones_like(a.previous)))
        self.assertEqual(info['sent_sha256'], block_hash(np.ones((50, 3))))
        self.assertFalse(a.previous.requires_grad)


if __name__ == '__main__':
    unittest.main()
