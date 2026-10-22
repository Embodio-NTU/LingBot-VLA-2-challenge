import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_package():
    manifest = json.loads((ROOT / "evidence/frozen-files.json").read_text())
    seen = set()
    for record in manifest:
        path = ROOT / record["path"]
        require(path.resolve().is_relative_to(ROOT), "Invalid manifest path")
        require(record["path"] not in seen, "Duplicate manifest path")
        seen.add(record["path"])
        require(path.is_file(), "Missing file: " + record["path"])
        require(path.stat().st_size == record["bytes"] and digest(path) == record["sha256"], "Changed file: " + record["path"])
    delivery = json.loads((ROOT / "evidence/training-delivery-sha256.json").read_text())
    for relative, expected in delivery.items():
        require(digest(ROOT / "training-repo" / relative) == expected, "Training delivery mismatch: " + relative)
    provenance = json.loads((ROOT / "run/provenance.original.json").read_text())["repo_files"]
    for relative, expected in provenance.items():
        require(digest(ROOT / "training-repo" / relative) == expected, "Run provenance mismatch: " + relative)
    normalization = ROOT / "training-repo/Training/data/normalization.json"
    require(digest(normalization) == "bccf8d00c0bae955802c9d9522383b8f38761e568af6a49852b64184f095a4bc", "Normalization mismatch")
    require(digest(normalization) == digest(ROOT / "historical-evaluation/configs/robotwin_norm.json"), "Training/evaluation normalization differs")
    print(json.dumps({"frozen_files_verified": len(manifest), "training_delivery_files_verified": len(delivery), "run_provenance_files_verified": len(provenance)}))


def verify_checkpoint(checkpoint):
    proof = json.loads((ROOT / "evidence/SOURCE_STRUCTURE.json").read_text())
    for part in ("model", "optimizer"):
        shards = list((checkpoint / part).glob("*.distcp"))
        require(len(shards) == proof[part]["shards"], "Shard count differs: " + part)
        require(sum(path.stat().st_size for path in shards) == proof[part]["bytes"], "Shard byte count differs: " + part)
        require(digest(checkpoint / part / ".metadata") == proof[part]["metadata_sha256"], "Metadata hash differs: " + part)
    for record in proof["extra_state"]:
        require(digest(checkpoint / "extra_state" / record["file"]) == record["sha256"], "Extra-state hash differs: " + record["file"])
    files = [path for path in checkpoint.rglob("*") if path.is_file()]
    require(len(files) == 266, "Unexpected checkpoint file count")
    require(sum(path.stat().st_size for path in files) == 52645422108, "Unexpected checkpoint byte count")
    print(json.dumps({"checkpoint_structure_verified": True, "files": 266, "bytes": 52645422108, "scope": "metadata/extra-state SHA256 and shard sizes; model tensor contents checked during export"}))


def verify_export(weights):
    expected = json.loads((ROOT / "evidence/VERIFIED.json").read_text())
    proof = json.loads((weights / "VERIFIED.json").read_text())
    for key in ("step", "tensors", "excluded_input_perturbation", "keys_shapes_match", "all_finite", "export_tensor_exact_match", "shards"):
        require(proof[key] == expected[key], "Export differs from historical evidence: " + key)
    expected_index = json.loads((ROOT / "evidence/model.safetensors.index.json").read_text())
    require(json.loads((weights / "model.safetensors.index.json").read_text()) == expected_index, "Export index differs")
    for shard in expected["shards"]:
        path = weights / shard["file"]
        require(path.stat().st_size == shard["bytes"] and digest(path) == shard["sha256"], "Export shard differs: " + shard["file"])
    print(json.dumps({"historical_export_shards_sha256_verified": len(expected["shards"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--weights", type=Path)
    arguments = parser.parse_args()
    verify_package()
    if arguments.checkpoint:
        verify_checkpoint(arguments.checkpoint.resolve())
    if arguments.weights:
        verify_export(arguments.weights.resolve())
