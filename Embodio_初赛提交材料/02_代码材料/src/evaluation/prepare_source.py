"""Build the inference source from package files without data, weights or a GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

SRC = Path(__file__).resolve().parent.parent


def prepare_source(output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"use a new source directory: {output}")
    shutil.copytree(SRC / "lingbot-vla-v2", output,
                    ignore=shutil.ignore_patterns(".git", "__pycache__"))
    subprocess.run(["patch", "--batch", "--forward", "-p1", "-i",
                    str(SRC / "History/integration.patch")], cwd=output, check=True)
    sys.path.insert(0, str(SRC / "Training"))
    from input_perturbation.install import install
    install(output)
    shutil.copytree(SRC / "History", output / "History",
                    ignore=shutil.ignore_patterns("__pycache__"))
    hashes = {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(output.rglob("*")) if p.is_file()}
    (output / "source_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    print(prepare_source(parser.parse_args().output))
