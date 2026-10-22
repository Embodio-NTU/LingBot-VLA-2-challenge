import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

import export_native
import prepare_inference
import verify


class CompatibilityTests(unittest.TestCase):
    def test_real_training_config_and_misplaced_mixture(self):
        specification = importlib.util.spec_from_file_location("frozen_config", verify.ROOT / "training-repo/Training/input_perturbation/config.py")
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        config = yaml.safe_load((verify.ROOT / "run/config.original.yaml").read_text())
        module.validate_training_config(config)
        broken = copy.deepcopy(config)
        broken["train"]["input_perturbation"]["input_mixture"] = config["data"]["aug"]["mixture"]
        with self.assertRaisesRegex(ValueError, "Unknown input perturbations"):
            module.validate_training_config(broken)

    def test_dcp_metadata_uses_two_model_levels(self):
        expected = json.loads((verify.ROOT / "evidence/EXCLUDED_INPUT_PERTURBATION.json").read_text())["tensors"]
        metadata = {"state.model." + name: SimpleNamespace(size=value["shape"]) for name, value in expected.items()}
        export_native.validate_perturbation_metadata(metadata)
        metadata["state.model.model.input_perturbation.null_state"].size = [54]
        with self.assertRaisesRegex(ValueError, "Unexpected perturbation"):
            export_native.validate_perturbation_metadata(metadata)

    def test_relocation_preserves_policy_settings_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "weights"
            weights.mkdir()
            destination = root / "deployment"
            arguments = ["prepare_inference.py", "--weights", str(weights), "--output", str(destination)]
            with patch.object(sys, "argv", arguments), patch.object(prepare_inference, "verify_export") as check:
                prepare_inference.main()
                check.assert_called_once_with(weights.resolve())
                with self.assertRaisesRegex(ValueError, "Output already exists"):
                    prepare_inference.main()
            original = yaml.safe_load((verify.ROOT / "historical-evaluation/configs/inference.yaml").read_text())
            relocated = yaml.safe_load((destination / "configs/inference.yaml").read_text())
            for section, key in (("data", "norm_stats_file"), ("data", "robot_config_root"), ("model", "tokenizer_path"), ("model", "model_path")):
                self.assertTrue(Path(relocated[section][key]).exists())
                relocated[section][key] = original[section][key]
            self.assertEqual(original, relocated)
            self.assertEqual((destination / "Qwen3-VL-4B-Instruct-config").resolve(), verify.ROOT / "tokenizer")
            self.assertEqual(verify.digest(destination / "scripts/inference_policy.py"), "74b63e82374751e426cee9b14d82efdc2dda825590408f16600723f92112e418")

    def test_export_verification_detects_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evidence = root / "evidence"
            weights = root / "weights"
            evidence.mkdir()
            weights.mkdir()
            shard = weights / "model.safetensors"
            shard.write_bytes(b"fixture")
            proof = dict(step=10500, tensors=1708, excluded_input_perturbation=5, keys_shapes_match=True, all_finite=True, export_tensor_exact_match=True, shards=[dict(file=shard.name, bytes=7, sha256=verify.digest(shard))])
            for directory in (evidence, weights):
                (directory / "VERIFIED.json").write_text(json.dumps(proof))
                (directory / "model.safetensors.index.json").write_text("{}")
            with patch.object(verify, "ROOT", root):
                verify.verify_export(weights)
                shard.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Export shard differs"):
                    verify.verify_export(weights)


if __name__ == "__main__":
    unittest.main()
