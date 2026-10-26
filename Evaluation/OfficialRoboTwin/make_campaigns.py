"""Generate one isolated dynamic official-eval campaign per checkpoint."""

from __future__ import annotations

import argparse
import json
import pathlib
import re


CHECKPOINTS = (
    ("C-16250", 16250, "C", "depth_c_16250"),
    ("C-16500", 16500, "C", "depth_c_16500"),
    ("D-16250", 16250, "D", "depth_d_16250"),
    ("D-16500", 16500, "D", "depth_d_16500"),
)
SETTINGS = ("clean", "randomized")


def tasks_from_training_list(path: pathlib.Path) -> list[str]:
    tasks = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 2 or fields[0] != "robotwin":
            raise ValueError(f"invalid canonical task row: {line!r}")
        tasks.append(fields[1])
    if len(tasks) != 50 or len(set(tasks)) != 50:
        raise ValueError(f"expected exactly 50 distinct RoboTwin tasks, got {len(tasks)}")
    return tasks


def build(args: argparse.Namespace) -> dict[str, dict]:
    stamp = args.stamp
    campaign_nodes = json.loads(pathlib.Path(args.nodes).read_text())
    tasks = tasks_from_training_list(pathlib.Path(args.task_list))
    if not campaign_nodes:
        raise ValueError("no node profiles were supplied")
    for n in campaign_nodes:
        if not n.get("idle_gpus"):
            raise ValueError(f"no eligible GPU slots for {n.get('host')}")

    # Assign each physical host to one campaign. This uses every eligible GPU
    # while keeping only one exported model per remote host.
    assigned: dict[str, dict[str, list[int]]] = {entry[0]: {} for entry in CHECKPOINTS}
    for index, node in enumerate(campaign_nodes):
        label = node.get("campaign_label", CHECKPOINTS[index % len(CHECKPOINTS)][0])
        if label not in assigned:
            raise ValueError(f"unknown campaign label {label!r} for host {node['host']}")
        gpu_ids = []
        for item in node["idle_gpus"]:
            gpu_ids.append(int(item["gpu"] if isinstance(item, dict) else item))
        assigned[label][node["host"]] = sorted(gpu_ids)

    output = {}
    for label, step, arm, model_alias in CHECKPOINTS:
        campaign_id = f"{stamp}-{label.lower()}"
        if not re.fullmatch(r"[A-Za-z0-9-]{1,24}", campaign_id):
            raise ValueError(f"invalid generated campaign id: {campaign_id}")
        nodes = []
        for spec in campaign_nodes:
            gpus = assigned[label].get(spec["host"], [])
            if not gpus:
                continue
            user = spec["user"]
            base_root = f"/var/tmp/lingbot-official-{stamp}-{label.lower()}-{user}"
            campaign_root = f"{base_root}/campaign-{campaign_id}"
            source_checkpoint = (
                f"/mnt/cyh/lingbot-depth-cd-16000-16500-restart-20261025T2330/{arm}"
                f"/output/checkpoints/global_step_{step}"
            )
            export_root = f"/dev/shm/lingbot-official-{stamp}-{label.lower()}-{user}/exports"
            node = {
                "host": spec["host"], "hostname": spec["hostname"], "user": user,
                "root": base_root, "campaign_id": campaign_id,
                "code": f"{campaign_root}/code", "source": spec["base_code"],
                "base_deployment": spec["base_deployment"],
                "deployment": f"{campaign_root}/deployment",
                "export_root": export_root, "source_checkpoint": source_checkpoint,
                "checkpoint_step": step, "checkpoint": model_alias,
                "checkpoint_label": label,
                "base_weights": "/media/home/chenyuhong/lingbot/models/lingbot-vla-v2-6b",
                "model_env": spec["model_env"], "sim_install": spec["sim_install"],
                "tokenizer": spec.get("tokenizer", "/media/home/chenyuhong/lingbot/models/Qwen3-VL-4B-Instruct-config"),
                "cuda": spec.get("cuda", "/media/home/chenyuhong/lingbot/envs/cuda128-build"),
                "gpu_lock_dir": f"/var/tmp/lingbot-official-gpu-locks-{user}",
                "port_base": 42000 + CHECKPOINTS.index((label, step, arm, model_alias)) * 1000,
                "idle_memory_mb": 100, "idle_utilization": 10,
                "restart_failed_slots": True, "max_daemon_launches": 2,
                "memory_per_worker_mb": int(spec.get("memory_per_worker_mb", 7000)),
                "memory_reserve_mb": int(spec.get("memory_reserve_mb", 8192)),
                "auto_worker_cap": int(spec.get("auto_worker_cap", 5)),
                "gpus": [{"gpu": gpu, "server_workers": 1,
                          "sim_workers": spec.get("sim_workers_by_gpu", {}).get(
                              str(gpu), spec.get("sim_workers", "auto")),
                          "auto_worker_cap": int(spec.get("auto_worker_cap", 5)),
                          "memory_per_worker_mb": int(spec.get("memory_per_worker_mb", 7000)),
                          "memory_reserve_mb": int(spec.get("memory_reserve_mb", 8192))}
                         for gpu in sorted(gpus)],
            }
            # Optional local snapshots make campaign preparation reproducible
            # on a host that does not retain an older inference deployment.
            # The scheduler stages these trees into the campaign root before
            # the checkpoint export runs; existing remote source paths remain
            # supported when these fields are omitted.
            for field in ("source_tree", "base_deployment_tree"):
                value = spec.get(field)
                if value is None:
                    value = getattr(args, field, None)
                if value:
                    node[field] = value
            nodes.append(node)

        jobs = [dict(job_id=f"{label}.{task}.{setting}", task=task, setting=setting,
                     target=100, chunk_size=10, seed_window=256, max_seed=100000,
                     episode_offset=0)
                for task in tasks for setting in SETTINGS]
        output[label] = {
            "campaign_id": campaign_id,
            "ledger": f"{args.output_dir}/{label}/ledger.sqlite",
            "state_file": f"{args.output_dir}/{label}/state.json",
            "report_file": f"{args.output_dir}/{label}/report.json",
            "poll_seconds": 1,
            "launch_check_seconds": 15,
            "assignment_concurrency": 32,
            # Source/deployment staging is independent per host.  A small
            # bounded fan-out keeps startup from serialising dozens of idle
            # GPUs while avoiding an uncontrolled scp storm.
            "bootstrap_concurrency": 4,
            "memory_policy": {"server_workers": 1, "sim_workers": "auto",
                              "auto_worker_cap": 5, "memory_per_worker_mb": 7000,
                              "memory_reserve_mb": 8192},
            "official_protocol": {"tasks": 50, "settings": list(SETTINGS),
                                   "episodes_per_task_setting": 100,
                                   "target_episodes": 10000, "mode": "combined",
                                   "k": 35, "H": 50, "flow_steps": 10,
                                   "precision": "bf16", "vision_attention": "flash_attention_2"},
            "nodes": nodes, "jobs": jobs,
        }
    return output


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", required=True, help="JSON list of reviewed remote profiles and eligible GPU ids")
    p.add_argument("--task-list", default="Training/data/train_clean.txt")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--stamp", required=True)
    p.add_argument("--source-tree", dest="source_tree",
                   help="local reviewed inference source snapshot to stage on each node")
    p.add_argument("--base-deployment-tree", dest="base_deployment_tree",
                   help="local reviewed deployment snapshot to stage on each node")
    args = p.parse_args()
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configs = build(args)
    for label, cfg in configs.items():
        path = output_dir / label / "campaign.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(json.dumps({label: {"nodes": len(cfg["nodes"]),
                              "slots": sum(len(n["gpus"]) for n in cfg["nodes"]),
                              "jobs": len(cfg["jobs"]),
                              "target": sum(j["target"] for j in cfg["jobs"]),
                              "campaign_id": cfg["campaign_id"]}
                      for label, cfg in configs.items()}, indent=2))


if __name__ == "__main__":
    main()
