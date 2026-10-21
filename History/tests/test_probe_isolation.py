import ast
import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import torch

from History.input_audit import describe_batch, record_training_batch


class ProbeIsolationTests(unittest.TestCase):
    def test_training_never_imports_or_calls_fixed_probes(self):
        source = Path(__file__).resolve().parents[2] / 'Training/train.py'
        tree = ast.parse(source.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, 'History.probes')
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, ('FixedProbes', 'fixed_probes'))

    def test_audit_records_batch_dependent_visual_counts(self):
        for count, expected in ((16, 3072), (12, 2304)):
            batch = dict(images=torch.zeros(count, 3, 256, 1536),
                         image_grid_thw=torch.tensor([1, 16, 16]).expand(count, 3, 3),
                         pil_images=torch.zeros(count, 3, 3, 224, 224),
                         future_pil_images=torch.zeros(count, 3, 3, 224, 224))
            evidence = describe_batch(batch)
            self.assertEqual(evidence['expected_visual_features'], expected)
            self.assertEqual(evidence['expected_image_placeholder_tokens'], expected)
            self.assertTrue(evidence['future_teacher_images'])
            self.assertFalse(evidence['future_images_in_policy_prefix'])

    def test_audit_failure_is_nonfatal(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as output:
            record_training_batch({}, directory, 0, 8001)
        self.assertIn('INPUT_AUDIT_ERROR', output.getvalue())


if __name__ == '__main__':
    unittest.main()
