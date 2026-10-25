"""Export and verify one checkpoint, then create an isolated inference deployment."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


ALIAS_MARKER = "# Campaign-local verified checkpoint alias"


def add_checkpoint_alias(rtc_config: Path, alias: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", alias):
        raise ValueError(f"invalid checkpoint alias: {alias!r}")
    if not rtc_config.is_file():
        raise FileNotFoundError(f"isolated RTC config is missing: {rtc_config}")
    config_text = rtc_config.read_text()
    if "CHECKPOINTS" not in config_text:
        raise RuntimeError(f"RTC config does not define checkpoint names: {rtc_config}")
    alias_statement = f"CHECKPOINTS = CHECKPOINTS + ({alias!r},)"
    if ALIAS_MARKER in config_text:
        if alias_statement not in config_text:
            raise RuntimeError("isolated RTC config already contains a different campaign alias")
        return
    rtc_config.write_text(config_text.rstrip() + f"\n\n{ALIAS_MARKER}\n{alias_statement}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    deployment = Path(cfg["deployment"])
    runtime_root = deployment.parent
    source_checkpoint = Path(cfg["source_checkpoint"])
    export_root = Path(cfg["export_root"])
    checkpoint_alias = cfg["checkpoint"]
    source_deployment = Path(cfg["base_deployment"])
    source_code = Path(cfg["source"])
    model_env = Path(cfg["model_env"])
    base_weights = Path(cfg["base_weights"])

    # Keep campaign-only model names in this isolated runtime copy. They are
    # intentionally absent from the shared RTC source tree.
    add_checkpoint_alias(Path(cfg["code"]) / "RTC" / "config.py", checkpoint_alias)

    if runtime_root.exists() and any(runtime_root.iterdir()):
        allowed = {"code", "prepare_node.py", "bootstrap.json"}
        unexpected = sorted(p.name for p in runtime_root.iterdir() if p.name not in allowed)
        if unexpected:
            raise FileExistsError(f"campaign runtime already contains unexpected files: {unexpected}")
    else:
        runtime_root.mkdir(parents=True, exist_ok=True)
    for path in (source_checkpoint, source_checkpoint / "model" / ".metadata",
                 source_checkpoint / "optimizer" / ".metadata", base_weights,
                 source_deployment / "scripts", source_deployment / "configs",
                 source_code / "History" / "export.py", model_env / "bin" / "python"):
        if not path.exists():
            raise FileNotFoundError(path)
    export_root.mkdir(parents=True, exist_ok=False)
    if shutil.disk_usage(export_root).free < int(cfg.get("minimum_export_free_bytes", 35 * 2**30)):
        raise RuntimeError(f"insufficient free space for verified export at {export_root}")

    target = export_root / checkpoint_alias
    env = dict(os.environ, PYTHONPATH=str(source_code), PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    started = time.time()
    log_path = runtime_root / "export.log"
    with log_path.open("x") as log:
        subprocess.run([
            str(model_env / "bin/python"), "-B", "-u", "-m", "History.export",
            "--checkpoint", str(source_checkpoint), "--base-weights", str(base_weights),
            "--output", str(target),
        ], env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
           timeout=float(cfg.get("export_timeout_s", 14400)))
    proof_path = target / "VERIFIED.json"
    proof = json.loads(proof_path.read_text())
    expected_step = int(cfg["checkpoint_step"])
    if (proof.get("step") != expected_step or proof.get("tensors") != 1708
            or proof.get("export_tensor_exact_match") is not True or "history" in proof):
        raise RuntimeError(f"checkpoint export proof does not match control checkpoint {expected_step}")

    deployment.mkdir(parents=True, exist_ok=False)
    for name in ("scripts", "configs"):
        (deployment / name).symlink_to(source_deployment / name, target_is_directory=True)
    (deployment / "models").symlink_to(export_root, target_is_directory=True)
    summary = dict(host=cfg["host"], hostname=cfg.get("hostname"),
                   checkpoint_label=cfg.get("checkpoint_label"), checkpoint_alias=checkpoint_alias,
                   source_checkpoint=str(source_checkpoint), checkpoint_step=expected_step,
                   verified=proof_path.is_file(), verified_proof=proof,
                   runtime_root=str(runtime_root), deployment=str(deployment),
                   export_root=str(export_root), elapsed_s=time.time() - started,
                   prepared_at=time.time())
    (runtime_root / "prepared.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("host", "checkpoint_label", "checkpoint_step",
                                              "verified", "elapsed_s")}), flush=True)


if __name__ == "__main__":
    main()
