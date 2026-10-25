import tempfile
import unittest
from pathlib import Path

from Evaluation.OfficialRoboTwin.prepare_node import add_checkpoint_alias


class PrepareNodeTests(unittest.TestCase):
    def test_campaign_alias_is_local_and_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "config.py"
            config.write_text("CHECKPOINTS = ('base',)\n")

            add_checkpoint_alias(config, "depth_c_16250")
            first = config.read_text()
            add_checkpoint_alias(config, "depth_c_16250")

            self.assertEqual(config.read_text(), first)
            self.assertIn("CHECKPOINTS = CHECKPOINTS + ('depth_c_16250',)", first)
            compile(first, str(config), "exec")

    def test_campaign_alias_rejects_conflicting_or_invalid_names(self):
        with tempfile.TemporaryDirectory() as td:
            config = Path(td) / "config.py"
            config.write_text("CHECKPOINTS = ('base',)\n")
            add_checkpoint_alias(config, "depth_c_16250")
            with self.assertRaises(RuntimeError):
                add_checkpoint_alias(config, "depth_d_16250")
            with self.assertRaises(ValueError):
                add_checkpoint_alias(config, "../outside")


if __name__ == "__main__":
    unittest.main()
