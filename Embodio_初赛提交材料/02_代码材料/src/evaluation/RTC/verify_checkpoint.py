"""Validate the submitted control export before any GPU model allocation."""
import argparse
import hashlib
import json
from pathlib import Path


def verify_checkpoint(directory):
    root = Path(directory).resolve()
    if not (root / "VERIFIED.json").is_file():
        raise FileNotFoundError("Missing VERIFIED.json: place the actual step-16000 inference export "
                                "in the checkpoint directory or set EVAL_CHECKPOINT_DIR. "
                                "The submission working copy intentionally contains no weights.")
    proof = json.loads((root / "VERIFIED.json").read_text())
    if (proof.get("step") != 16000 or proof.get("tensors") != 1708
            or proof.get("export_tensor_exact_match") is not True):
        raise ValueError("Expected an exact, verified 1708-tensor step-16000 export")
    if "history" in proof or (root / "history.pt").exists():
        raise ValueError("The submitted control model must not include history weights")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    shards = proof.get("shards", [])
    names = [s["file"] for s in shards]
    if (len(index) != 1708 or not names or len(set(names)) != len(names)
            or set(index.values()) != set(names)
            or {p.name for p in root.glob("*.safetensors")} != set(names)):
        raise ValueError("Checkpoint index, proof and shard files disagree")
    for shard in shards:
        name = shard["file"]
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid shard filename")
        path = root / name
        if path.stat().st_size != shard["bytes"]:
            raise ValueError(f"Checkpoint shard size mismatch: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != shard["sha256"]:
            raise ValueError(f"Checkpoint shard hash mismatch: {name}")
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    verify_checkpoint(parser.parse_args().checkpoint)
    print("CHECKPOINT_FILES_VERIFIED")
