#!/usr/bin/env python3
"""Convert T-Rex JSON rows with baked 16x31 EEF chunks to LeRobot v3."""
from __future__ import annotations

import argparse
import json
import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image


ACTION_CHUNK = 16
ACTION_DIM = 31


def _load_rows(path: Path) -> list[dict]:
    value = json.loads(path.read_text())
    if isinstance(value, dict):
        for key in ("data", "rows", "episodes"):
            if key in value and isinstance(value[key], list):
                value = value[key]
                break
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def _image_path(root: Path, value: str) -> Path:
    path = Path(value)
    candidates = [path] if path.is_absolute() else [root / path, root / "trex" / path]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Image reference does not exist: {value}")


def _as_array(row: dict, key: str, shape: tuple[int, ...]) -> np.ndarray:
    value = np.asarray(row[key], dtype=np.float32)
    if value.shape != shape:
        raise ValueError(f"{key} shape {value.shape} != {shape}")
    return value


def _state(row: dict) -> np.ndarray:
    for key in ("state_fast", "state_slow", "state"):
        if key in row:
            return np.asarray(row[key], dtype=np.float32)
    raise KeyError("row has no state_fast/state_slow/state")


def _episode_key(row: dict, root: Path) -> str:
    for key in ("episode_id", "source_episode_id", "segment_id"):
        if row.get(key) is not None:
            return str(row[key])
    paths = row.get("input_image_slow") or row.get("image_old_slow") or []
    path = paths[0] if isinstance(paths, list) else paths
    return str(Path(path).parent)


def _image_refs(row: dict) -> tuple[str, str]:
    slow = row.get("input_image_slow", row.get("image_old_slow"))
    fast = row.get("input_image_fast", row.get("image_old_fast"))
    if isinstance(slow, list):
        slow = slow[0]
    if isinstance(fast, list):
        fast = fast[0]
    if not slow or not fast:
        raise ValueError("Each row needs one slow RGB and one fast RGB image")
    return str(slow), str(fast)


def _stats(rows: list[dict]) -> dict:
    valid_actions = []
    for row in rows:
        action = _as_array(row, "action", (ACTION_CHUNK, ACTION_DIM))
        pad = np.asarray(row.get("action_is_pad", [False] * ACTION_CHUNK), dtype=bool)
        if pad.shape != (ACTION_CHUNK,):
            raise ValueError("action_is_pad must have shape [16]")
        valid_actions.append(action[~pad])
    actions = np.concatenate(valid_actions, axis=0)
    if not len(actions):
        raise ValueError("Training actions are all padded")
    states = np.stack([_state(row) for row in rows])
    if states.shape[-1] != ACTION_DIM:
        raise ValueError(f"state dimension is {states.shape[-1]}, expected {ACTION_DIM}")
    def one(values: np.ndarray) -> dict:
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite state/action values")
        return {"mean": values.mean(axis=0).tolist(), "std": np.maximum(values.std(axis=0), 1e-6).tolist(),
                "min": values.min(axis=0).tolist(), "max": values.max(axis=0).tolist(),
                "q01": np.quantile(values, .01, axis=0).tolist(), "q99": np.quantile(values, .99, axis=0).tolist()}
    return {"norm_stats": {
        "observation.state.arm.position": one(states[:, :9]),
        "observation.state.hand.position": one(states[:, 9:]),
        "action.arm.position": one(actions[:, :9]),
        "action.hand.position": one(actions[:, 9:]),
    }, "count": int(len(rows)), "valid_action_count": int(len(actions))}


def _features(slow_shape: tuple[int, int, int], fast_shape: tuple[int, int, int]) -> dict:
    image = lambda shape: {"dtype": "image", "shape": tuple(shape), "names": ["height", "width", "channel"]}
    return {
        "observation.images.camera_top": image(slow_shape),
        "observation.images.camera_wrist_right": image(fast_shape),
        "observation.state": {"dtype": "float32", "shape": (ACTION_DIM,), "names": ["state"]},
        "action": {"dtype": "float32", "shape": (ACTION_CHUNK, ACTION_DIM), "names": ["chunk", "action"]},
        "action_is_pad": {"dtype": "bool", "shape": (ACTION_CHUNK,), "names": ["chunk"]},
    }


def _convert_split(rows: list[dict], split: str, source_root: Path, out_root: Path, repo_id: str, stats: dict) -> None:
    if not rows:
        raise ValueError(f"No rows in {split}")
    slow_ref, fast_ref = _image_refs(rows[0])
    with Image.open(_image_path(source_root, slow_ref)) as image:
        slow_shape = (image.height, image.width, 3)
    with Image.open(_image_path(source_root, fast_ref)) as image:
        fast_shape = (image.height, image.width, 3)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset.create(
        repo_id=repo_id, root=out_root, fps=30, features=_features(slow_shape, fast_shape),
        robot_type="trex_sharpa_right", use_videos=True, image_writer_processes=0, image_writer_threads=4,
    )
    episodes: OrderedDict[str, list[dict]] = OrderedDict()
    for row in rows:
        episodes.setdefault(_episode_key(row, source_root), []).append(row)
    frame_index = 0
    for episode_rows in episodes.values():
        for row in episode_rows:
            slow_ref, fast_ref = _image_refs(row)
            state = _state(row)
            action = _as_array(row, "action", (ACTION_CHUNK, ACTION_DIM))
            pad = np.asarray(row.get("action_is_pad", [False] * ACTION_CHUNK), dtype=bool)
            if pad.shape != (ACTION_CHUNK,):
                raise ValueError(f"action_is_pad shape {pad.shape} != {(ACTION_CHUNK,)}")
            with Image.open(_image_path(source_root, slow_ref)) as image:
                slow = np.asarray(image.convert("RGB"), dtype=np.uint8)
            with Image.open(_image_path(source_root, fast_ref)) as image:
                fast = np.asarray(image.convert("RGB"), dtype=np.uint8)
            dataset.add_frame({
                "observation.images.camera_top": slow,
                "observation.images.camera_wrist_right": fast,
                "observation.state": state,
                "action": action,
                "action_is_pad": pad,
                "task": str(row.get("input_prompt", row.get("language_instruction", "pick and plug the tube"))),
            })
            frame_index += 1
        dataset.save_episode()
    dataset.finalize()
    (out_root / "meta" / f"trex_norm_stats_{split}.json").write_text(json.dumps(stats, indent=2) + "\n")
    (out_root / f"rows_{split}.json").write_text(json.dumps({"rows": len(rows), "episodes": len(episodes)}, indent=2) + "\n")


def _source_id(row: dict) -> int:
    if "source_episode_id" not in row:
        raise ValueError("Source episode identity is required for leakage-free splitting")
    return int(row["source_episode_id"])


def _split_rows(rows: list[dict], validation_sources: list[int]) -> tuple[list[dict], list[dict]]:
    heldout = set(map(int, validation_sources))
    if not heldout:
        raise ValueError("Empty held-out source episode list")
    present = {_source_id(row) for row in rows}
    if not heldout <= present:
        raise ValueError(f"Missing held-out sources: {sorted(heldout - present)}")
    train = [row for row in rows if _source_id(row) not in heldout]
    val = [row for row in rows if _source_id(row) in heldout]
    if not train or not val:
        raise ValueError("Both train and validation rows are required")
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True, help="Extracted archive root containing trainer/")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="trex-tube1009-rgb")
    args = parser.parse_args()
    source_root = args.source_root / "trainer" / "datasets" / "all1234"
    trex_root = source_root / "trex"
    if not trex_root.is_dir():
        raise FileNotFoundError(trex_root)
    train_file = next((p for p in [source_root / "train.json", trex_root / "train.json"] if p.is_file()), None)
    if train_file is None:
        raise FileNotFoundError("train.json")
    rows = _load_rows(train_file)
    split_file = source_root / "experiment_split.json"
    if split_file.is_file():
        split = json.loads(split_file.read_text())
        train_rows, val_rows = _split_rows(rows, split["validation_sources"])
    else:
        val_file = next((p for p in [source_root / "val.json", trex_root / "val.json"] if p.is_file()), None)
        if val_file is None:
            raise FileNotFoundError("experiment_split.json or explicit val.json is required")
        train_rows, val_rows = rows, _load_rows(val_file)
    train_ids = sorted({_source_id(row) for row in train_rows})
    val_ids = sorted({_source_id(row) for row in val_rows})
    if set(train_ids) & set(val_ids):
        raise ValueError("Source episode leakage between train and validation")
    stats = _stats(train_rows)  # Never fit normalization on validation data.
    args.output_root.mkdir(parents=True, exist_ok=False)
    for name, split_rows in [("train", train_rows), ("val", val_rows)]:
        _convert_split(split_rows, name, trex_root, args.output_root / name, f"{args.repo_id}-{name}", stats)
    stats_path = args.output_root / "norm_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")
    manifest = dict(kind="trex_source_episode_split_v1", rows=dict(train=len(train_rows), val=len(val_rows)),
                    train_source_ids=train_ids, val_source_ids=val_ids,
                    source_rows_sha256=hashlib.sha256(train_file.read_bytes()).hexdigest(),
                    split_sha256=hashlib.sha256(split_file.read_bytes()).hexdigest() if split_file.is_file() else None,
                    norm_stats_sha256=hashlib.sha256(stats_path.read_bytes()).hexdigest(),
                    fps=30, action_shape=[16, 31], state_shape=[31], tactile=False,
                    action_padding_excluded_from_stats=True)
    (args.output_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.output_root), **manifest), indent=2))


if __name__ == "__main__":
    main()
