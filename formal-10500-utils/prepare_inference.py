import argparse
import json
from pathlib import Path
import shutil

import yaml

from verify import ROOT, require, verify_export, verify_package


def main():
    parser = argparse.ArgumentParser(description="Relocate the historical native inference deployment into a new directory.")
    parser.add_argument("--weights", type=Path, required=True, help="Verified native export containing 1708 tensors")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    verify_package()
    weights = arguments.weights.resolve()
    destination = arguments.output.resolve()
    require(not destination.exists(), "Output already exists")
    verify_export(weights)
    destination.mkdir(parents=True)
    shutil.copytree(ROOT / "historical-evaluation/scripts", destination / "scripts")
    shutil.copytree(ROOT / "historical-evaluation/configs", destination / "configs")
    (destination / "models").mkdir()
    (destination / "models/hard_p1p2_v6_10500").symlink_to(weights, target_is_directory=True)
    (destination / "Qwen3-VL-4B-Instruct-config").symlink_to(ROOT / "tokenizer", target_is_directory=True)
    norm_path = destination / "configs/robotwin_norm.json"
    config_path = destination / "configs/inference.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["data"]["norm_stats_file"] = str(norm_path)
    config["data"]["robot_config_root"] = str(destination / "configs/robot_configs")
    config["model"]["tokenizer_path"] = str(destination / "Qwen3-VL-4B-Instruct-config")
    config["model"]["model_path"] = str(weights)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    robot_path = destination / "configs/robot_configs/robotwin.yaml"
    robot = yaml.safe_load(robot_path.read_text())
    robot["norm_stats"] = str(norm_path)
    robot_path.write_text(yaml.safe_dump(robot, sort_keys=False))
    (destination / "RELOCATION.json").write_text(json.dumps({"package": str(ROOT), "weights": str(weights), "only_runtime_paths_changed": True, "inference_source": str(ROOT / "inference-source")}, indent=2) + "\n")
    print("Prepared", destination)


if __name__ == "__main__":
    main()
