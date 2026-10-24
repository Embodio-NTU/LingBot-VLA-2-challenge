"""Bounded actual-S1 checkpoint probe: one B8 backward, restore, exact replay.

Zero optimizer updates. The remaining global1024 work is deliberately discarded;
this does not claim a full S1 global1024 update or a nonempty-Adam model resume.
The latter is covered separately by CPU and synthetic NCCL update tests.
"""
import argparse
from dataclasses import replace
from datetime import timedelta
import hashlib
import json
import os
import time
from pathlib import Path

from s1_process_title import set_training_title
PROCESS_TITLE = (set_training_title() if os.environ.get('LOCAL_RANK') is not None
                 else {'backend': None, 'reason': 'not a GPU rank'})
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import torch.distributed as dist

from s1_elastic import (CheckpointStore, ElasticOptimizer, GlobalSampler, atomic_json,
                        load_distributed, partition_update, save_distributed)
from s1_elastic_train import broadcast, load_batch
from s1_logic import S1Config, sha256, generator
from s1_run_policy import validate_policy
from s1_supervisor import WorkerControl


def tensor_digest(values):
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'manifest', 'prefix-export', 'out', 'attempt', 'config'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--updates', type=int, required=True)
    p.add_argument('--validate-every', type=int)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    atomic_json(Path(a.attempt)/f'process_title_rank{os.environ.get("RANK", "0")}.json', PROCESS_TITLE)
    if not os.environ.get('S1_ATTEMPT_TOKEN'):
        raise RuntimeError('Launch through s1_supervisor --model-probe')
    rank, world = int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=10))
    torch.set_num_threads(4)
    torch.manual_seed(20261022)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = Path(a.root)
    os.environ['PRISMWAM_WEIGHTS_ROOT'] = str(root / 'weights')
    from s1_data import CleanWindows
    from s1_runtime import S1Runtime
    from s1_optim import checked_trainables, frozen_digest
    from s1_microbatch import encode_microbatch
    config = S1Config(**json.loads(Path(a.config).read_text()))
    policy = validate_policy(Path(a.out)/'run_policy.json', a.manifest, a.config, a.prefix_export,
                             updates=a.updates, world=world)
    store = CheckpointStore(a.out)
    control = WorkerControl(a.attempt) if rank == 0 else None
    manifest = store.root / 'probe_manifest.json'
    if rank == 0 and not manifest.exists():
        full = json.loads(Path(a.manifest).read_text())
        rows, tasks = [], set()
        import h5py
        for row in full['episodes']:
            if row['split'] != 'train' or row['task'] in tasks:
                continue
            row = dict(row)
            for key in ('path', 'instruction_path', 'depth_path', 'depth_scale_path'):
                row[key] = str((Path(a.manifest).parent / row[key]).resolve())
            with h5py.File(row['path']) as f:
                length = len(f['joint_action/vector'])
            row['anchors'] = sorted(set(int(i * (length - 1) / 63) for i in range(64)))
            rows.append(row)
            tasks.add(row['task'])
            if len(rows) == 32:
                break
        atomic_json(manifest, dict(full, episodes=rows, development_split='bounded32-task actual-model resume probe'))
    if dist.is_initialized():
        dist.barrier()
    dataset = CleanWindows(manifest, 'train', str(root / 'reference/robotwin'))
    runtime = S1Runtime(root, Path(a.prefix_export), f'cuda:{rank}',
                        optimize_vae_channels_last=config.vae_channels_last, config=config)
    named = checked_trainables(runtime.adapter, runtime.model, runtime.prefix)
    frozen = broadcast(frozen_digest(runtime.model, runtime.prefix) if rank == 0 else None)
    provenance = {'run_policy': policy, 'mode': 'bounded-actual-S1-zero-update-probe', 'config': config.as_dict(),
                  'vae_layout': runtime.vae_layout_receipt,
                  'full_manifest_sha256': sha256(a.manifest), 'probe_manifest_sha256': sha256(manifest),
                  'prefix_manifest_sha256': sha256(Path(a.prefix_export) / 'manifest.json'),
                  'frozen_loaded_weights_sha256': frozen,
                  'source': {f.name: sha256(f) for f in [*Path(__file__).parent.glob('s1_*.py'),
                             Path(__file__), Path(__file__).with_name('adapter.py'),
                             Path(__file__).with_name('prefix.py'), Path(__file__).with_name('prefix_patch.py')]}}
    if rank == 0:
        store.set_base(provenance)
    if dist.is_initialized():
        dist.barrier()
    optim = ElasticOptimizer(named, config, rank, world)
    sampler = GlobalSampler(len(dataset), config.seed)
    restored = None
    if a.resume:
        restored = load_distributed(store, optim, sampler)
    else:
        if not broadcast(control.phase('checkpoint', 0) if rank == 0 else None):
            raise SystemExit(75)
        save_distributed(store, optim, sampler)
    if not broadcast(control.phase('training', optim.update) if rank == 0 else None):
        raise SystemExit(75)
    frozen_versions = [(p, p._version) for module in (runtime.model, runtime.prefix)
                       for p in module.parameters() if not p.requires_grad]
    initial = tensor_digest(optim.master)
    # Real-model objective acceptance at B1, before the configured B8/B4 probe.
    sample = dataset.get(len(dataset)//2, generator(config.seed, 'objective'), False, False)
    none = {k: torch.zeros(1, dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
    torch.cuda.reset_peak_memory_stats()
    encoded = runtime.encode(sample, generator(config.seed, 'objective-noise'), none, config)
    with torch.no_grad():
        loss, parts = runtime.loss(encoded)
    assert [float(x) for x in parts[2:]] == [0.,0.], 'Fresh zero gates must reproduce Star'
    assert float(loss) == float(parts[1]), 'Fresh objective must equal action term'
    acceptance = {'zero_gate_anchor_exact_zero': True, 'objective': 'action_flow_plus_frozen_star_velocity_mse',
                  'fresh_parts': [float(x) for x in parts], 'trainable_tensors': len(named),
                  'trainable_parameters': sum(p.numel() for p in named.values())}
    for gate_value, label in ((0., 'zero_gate'), (.1, 'open_gate')):
        with torch.no_grad():
            for layer in runtime.adapter.layers: layer.theta.fill_(gate_value)
        started = time.monotonic()
        loss, parts = runtime.loss(encoded)
        assert torch.allclose(loss, parts[1]+parts[3], rtol=0., atol=1e-6)
        loss.backward()
        finite = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in named.values())
        families = {f: any(float(p.grad.abs().max()) > 0 for n,p in named.items() if f in n)
                    for f in ('projection','theta','vlm_k','vlm_v')}
        assert finite and families['theta']
        if gate_value: assert all(families.values())
        assert all(p.grad is None for module in (runtime.model,runtime.prefix)
                   for p in module.parameters() if not p.requires_grad)
        acceptance[label] = dict(finite_gradients=finite, nonzero_families=families,
                                 parts=[float(x) for x in parts], seconds=time.monotonic()-started)
        for p_ in named.values(): p_.grad=None
        del loss,parts
    acceptance['b1_peak_allocated'] = torch.cuda.max_memory_allocated()
    acceptance['b1_peak_reserved'] = torch.cuda.max_memory_reserved()
    del encoded,sample
    assert frozen_digest(runtime.model,runtime.prefix) == frozen, 'Frozen weights changed'
    acceptance['frozen_digest_unchanged'] = True
    atomic_json(Path(a.attempt)/f'objective_acceptance_rank{rank}.json',acceptance)
    load_distributed(store,optim,sampler)
    torch.cuda.empty_cache()

    def probe():
        if not broadcast(control.phase('training', 0) if rank == 0 else None):
            raise SystemExit(75)
        torch.cuda.reset_peak_memory_stats()
        started=time.monotonic()
        global_positions = sampler.next_update()
        plan = list(partition_update(global_positions, rank, world, config.microbatch))
        micro = plan[0]
        samples, gens, decisions = load_batch(dataset, micro, config, 0)
        encoded = encode_microbatch(runtime, samples, gens, decisions, replace(config, microbatch=len(micro)))
        loss, parts = runtime.loss(encoded)
        optim.backward_samples(loss, len(micro))
        row = {'loss': float(loss.detach()), 'positions': micro,
               'gradient_sha256': tensor_digest({n: p.grad for n, p in optim.master.items()}),
               'target_sha256': tensor_digest({str(i): t for i, t in enumerate(encoded[3])}),
               'decision': [{k: bool(v) for k, v in d.items()} for d in decisions],
               'full_partition_local_samples': sum(map(len, plan)),
               'global_distinct_samples': len(set(i for i, _ in global_positions))}
        metrics.append(dict(seconds=time.monotonic()-started, microbatch=len(micro),
                            parts=[float(x) for x in parts],peak_allocated=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved()))
        del encoded, loss, parts, samples, gens, decisions
        return row

    metrics=[]
    first = probe()
    # load_state_dict must clear partial FP32 accumulators and adapter gradients.
    replay_restore = load_distributed(store, optim, sampler)
    if tensor_digest(optim.master) != initial:
        raise RuntimeError('Master restore differs')
    second = probe()
    if first != second:
        raise RuntimeError('Actual-model same-world partial-update replay differs')
    if not all(p._version == version for p, version in frozen_versions):
        raise RuntimeError('A frozen parameter was modified')
    receipt = {'status': 'PASS_ACTUAL_S1_PARTIAL_UPDATE_REPLAY', 'rank': rank, 'world': world,
               'vae_layout': runtime.vae_layout_receipt,
               'objective_acceptance': acceptance, 'microbatch_metrics': metrics,
               'optimizer_updates': optim.update, 'partial_samples_per_probe': len(first['positions']),
               'full_global_update_executed': False, 'resume': restored, 'replay_restore': replay_restore,
               'exact_replay': True, 'frozen_versions_unchanged': True, 'trace': first,
               'master_sha256': initial, 'peak_allocated': torch.cuda.max_memory_allocated(),
               'peak_reserved': torch.cuda.max_memory_reserved()}
    atomic_json(Path(a.attempt) / f'model_probe_rank{rank}.json', receipt)
    # Discard all partial state; the only committed checkpoint remains step0.
    load_distributed(store, optim, sampler)
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        atomic_json(Path(a.attempt) / 'probe_complete.json', {'world': world, 'optimizer_updates': 0})
        control.phase('finished', 0)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
