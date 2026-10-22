import argparse
import importlib.util
import json
from pathlib import Path
import sys

from verify import ROOT, require, verify_checkpoint, verify_export, verify_package


def validate_perturbation_metadata(metadata):
    expected = json.loads((ROOT / "evidence/EXCLUDED_INPUT_PERTURBATION.json").read_text())["tensors"]
    actual = {name.removeprefix("state.model."): list(value.size) for name, value in metadata.items() if "input_perturbation." in name}
    require(actual == {name: value["shape"] for name, value in expected.items()}, "Unexpected perturbation keys/shapes; refusing export")


def main():
    parser = argparse.ArgumentParser(description="Export the verified 10500 DCP for the frozen native inference implementation.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True, help="Original lingbot-vla-v2-6b safetensors directory, used for expected keys/shapes")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing directories are rejected")
    arguments = parser.parse_args()
    require(not sys.flags.optimize, "Do not use python -O: the frozen exporter uses assertions")
    verify_package()
    verify_checkpoint(arguments.checkpoint.resolve())
    require(not arguments.output.exists(), "Output already exists")
    require(any(arguments.base_model.glob("*.safetensors")), "Base-model safetensors are required")
    sys.path.insert(0, str(ROOT / "training-source"))
    specification = importlib.util.spec_from_file_location("formal10500_frozen_export", ROOT / "historical-evaluation/export.original.py")
    exporter = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(exporter)
    from torch.distributed.checkpoint import FileSystemReader
    metadata = FileSystemReader(str(arguments.checkpoint / "model")).read_metadata().state_dict_metadata
    validate_perturbation_metadata(metadata)
    exporter.BASE = arguments.base_model.resolve()
    exporter.main(argparse.Namespace(source=str(arguments.checkpoint.resolve()), dest=str(arguments.output.resolve()), step=10500))
    verify_export(arguments.output.resolve())


if __name__ == "__main__":
    main()
