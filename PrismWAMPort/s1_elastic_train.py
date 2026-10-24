"""Elastic S1 worker. Launched only by s1_supervisor.py; explicit finite stop.

The scientific runtime/objective is reused unchanged. Collectives occur only
after all local microbatches, so unequal tails do not require dummy forwards.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
import json
import os
from pathlib import Path
import time

from s1_process_title import set_training_title
PROCESS_TITLE = (set_training_title() if os.environ.get('LOCAL_RANK') is not None
                 else {'backend': None, 'reason': 'not a GPU rank'})
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
import torch.distributed as dist

from s1_elastic import (CheckpointStore, ElasticOptimizer, GlobalSampler, atomic_json,
                        load_distributed, partition_update, save_distributed, MAX_WORLD)
from s1_logic import S1Config, generator, sha256
from s1_supervisor import WorkerControl
from s1_run_policy import validate_policy


def broadcast(value):
    values = [value]
    if dist.is_initialized():
        dist.broadcast_object_list(values, src=0)
    return values[0]


def load_batch(dataset, positions, config, update):
    samples, generators, decisions = [], [], []
    for index, ordinal in positions:
        gen = generator(config.seed, 'train', ordinal)
        decision = config.decisions(update, gen)
        samples.append(dataset.get(index, gen, bool(decision['photo']), bool(decision['style'])))
        generators.append(gen)
        decisions.append(decision)
    return samples, generators, decisions


def iter_batches(dataset, plan, config, update):
    if not config.cpu_prefetch:
        for positions in plan:
            yield positions, load_batch(dataset, positions, config, update)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='s1_elastic_cpu') as pool:
        pending = pool.submit(load_batch, dataset, plan[0], config, update)
        for i, positions in enumerate(plan):
            batch = pending.result()
            if i + 1 < len(plan):
                pending = pool.submit(load_batch, dataset, plan[i + 1], config, update)
            yield positions, batch


def verify_full_manifest(path):
    rows = json.loads(Path(path).read_text())['episodes']
    groups, seen = {}, set()
    for row in rows:
        identity = (row['task'], row['episode'])
        if identity in seen:
            raise ValueError('Duplicate train/validation episode')
        seen.add(identity)
        counts = groups.setdefault(row['task'], {'train': 0, 'val': 0})
        counts[row['split']] += 1
    if len(groups) != 50 or any(v != {'train': 45, 'val': 5} for v in groups.values()):
        raise ValueError('Require full 2500 clean episode 2250/250 split')


def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'manifest', 'prefix-export', 'out', 'attempt', 'config'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--updates', type=int, required=True)
    p.add_argument('--validate-every', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--verify-resume', action='store_true')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    atomic_json(Path(a.attempt)/f'process_title_rank{os.environ.get("RANK", "0")}.json', PROCESS_TITLE)
    if not os.environ.get('S1_ATTEMPT_TOKEN'):
        raise RuntimeError('Use the ownership-aware supervisor')
    # Global rank partitions the batch; the local rank only picks this node's GPU.
    local, world = int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
    rank = int(os.environ.get('RANK', local))
    if not 1 <= world <= MAX_WORLD:
        raise ValueError(f'World size cap is {MAX_WORLD}')
    torch.cuda.set_device(local)
    if world > 1:
        # Nodes load the frozen model at different speeds before the first collective.
        dist.init_process_group('nccl', timeout=timedelta(minutes=10 if world <= 8 else 60))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = S1Config(**json.loads(Path(a.config).read_text()))
    if not 5 <= a.updates <= config.total_updates or a.updates % 5:
        raise ValueError('Explicit stopping update must be a multiple of five within schedule')
    torch.manual_seed(config.seed)
    policy = None if a.smoke else validate_policy(Path(a.out)/'run_policy.json', a.manifest, a.config,
                                                   a.prefix_export, updates=a.updates, world=world)
    store = CheckpointStore(a.out)
    control = WorkerControl(a.attempt) if rank == 0 else None
    root = Path(a.root)
    runtime = train = val = None
    if a.smoke:
        if a.updates > 20:
            raise ValueError('Synthetic GPU smoke is bounded to 20 optimizer updates')
        model = torch.nn.Linear(4, 2, device=f'cuda:{local}')
        named = dict(model.named_parameters())
        size = 2053
        provenance = {'mode': 'synthetic-GPU-infrastructure-smoke', 'config': config.as_dict(), 'size': size}
    else:
        os.environ['PRISMWAM_WEIGHTS_ROOT'] = str(root / 'weights')
        from s1_data import CleanWindows
        from s1_runtime import S1Runtime
        from s1_optim import checked_trainables, frozen_digest
        verify_full_manifest(a.manifest)
        # Full-file hashing on every rank would re-read the shared cache once per
        # rank; rank0 verifies it, all ranks keep the embedded provenance checks.
        train = CleanWindows(a.manifest, 'train', str(root / 'reference/robotwin'), verify_hashes=rank == 0)
        val = CleanWindows(a.manifest, 'val', str(root / 'reference/robotwin'), verify_hashes=rank == 0)
        runtime = S1Runtime(root, Path(a.prefix_export), f'cuda:{local}',
                            optimize_vae_channels_last=config.vae_channels_last, config=config)
        named = checked_trainables(runtime.adapter, runtime.model, runtime.prefix)
        size = len(train)
        # Digest the actual loaded immutable tensors once per process generation,
        # never copy the model or hash targets in the per-update hot loop.
        frozen = broadcast(frozen_digest(runtime.model, runtime.prefix) if rank == 0 else None)
        provenance = {'run_policy': policy, 'mode': 'S1-full-clean', 'config': config.as_dict(), 'global_batch': 1024,
                      'vae_layout': runtime.vae_layout_receipt,
                      'data_manifest': {'path': str(Path(a.manifest).resolve()), 'sha256': sha256(a.manifest)},
                      'prefix_manifest': {'path': str(Path(a.prefix_export).resolve()),
                                          'sha256': sha256(Path(a.prefix_export) / 'manifest.json')},
                      'frozen_loaded_weights_sha256': frozen,
                      'photo_config': sha256(Path(__file__).with_name('s1_photometric.json')),
                      'augmentation_source': sha256(Path(__file__).parent.parent / 'Augmentation/V6/augment.py'),
                      'star_stats': sha256(root / 'weights/THUSI-Lab/PrismWAM-Star/robotwin/action_stats.pt'),
                      'source': {f.name: sha256(f) for f in [*Path(__file__).parent.glob('s1_*.py'),
                                 Path(__file__).with_name('adapter.py'), Path(__file__).with_name('prefix.py'),
                                 Path(__file__).with_name('prefix_patch.py')]}}
    if rank == 0:
        store.set_base(provenance)
    if dist.is_initialized():
        dist.barrier()
    optim = ElasticOptimizer(named, config, rank, world)
    sampler = GlobalSampler(size, config.seed)
    if a.resume:
        receipt = load_distributed(store, optim, sampler)
        atomic_json(Path(a.attempt) / f'resume_rank{rank}.json', receipt)

    if a.verify_resume:
        if not a.resume or runtime is None:
            raise ValueError('Real-model resume is required for replay acceptance')
        from s1_resume_acceptance import verify_resume
        acceptance = verify_resume(runtime, train, optim, sampler, store, config, rank, world, load_batch)
        atomic_json(Path(a.attempt)/f'resume_acceptance_rank{rank}.json', acceptance)

    def phase(name):
        permitted = broadcast(control.phase(name, optim.update) if rank == 0 else None)
        if not permitted:
            raise SystemExit(75)

    def checkpoint():
        phase('checkpoint')
        save_distributed(store, optim, sampler)
        decision = broadcast(control.checkpoint_decision(optim.update) if rank == 0 else None)
        if decision == 'restart':
            return False
        if decision != 'continue':
            raise RuntimeError('Unknown supervisor decision')
        return True

    def validate():
        phase('evaluation')
        # Evaluation is deterministic/explicit-generator based and preserves
        # incidental global RNG; rank state is identical before/after it.
        from s1_elastic import local_rng, restore_local_rng
        rng = local_rng()
        try:
            if runtime is None:
                metrics = {'synthetic': True, 'rank': rank}
            else:
                from s1_monitor import evaluate, validation_indices
                metrics = evaluate(runtime, val, config, validation_indices(val)[rank::world])
            gathered = [None] * world
            if dist.is_initialized():
                dist.all_gather_object(gathered, metrics)
            else:
                gathered = [metrics]
            if rank == 0:
                atomic_json(Path(a.attempt) / f'validation_{optim.update}.json', {'step': optim.update, 'ranks': gathered})
        finally:
            restore_local_rng(rng)
        phase('training')

    # Initial committed model/masters make pre-update5 preemption resumable.
    # It is a run-owned step0 milestone, not a duplicated frozen-model base.
    if not a.resume and not checkpoint():
        return
    validate()
    while optim.update < a.updates:
        phase('training')
        start = time.monotonic()
        positions = sampler.next_update()
        plan = list(partition_update(positions, rank, world, config.microbatch))
        local_loss = 0.
        local_parts = None
        torch.cuda.reset_peak_memory_stats()
        if a.smoke:
            for micro in plan:
                xs, ys = [], []
                for index, ordinal in micro:
                    gen = generator(config.seed, 'train', ordinal)
                    config.decisions(optim.update, gen)
                    xs.append(torch.randn(4, generator=gen))
                    ys.append(torch.tensor([index / size, ordinal / 20000]))
                x, y = torch.stack(xs).cuda(), torch.stack(ys).cuda()
                loss = (model(x) - y).square().mean()
                optim.backward_samples(loss, len(micro))
                local_loss += loss.detach() * len(micro)
        else:
            from s1_microbatch import encode_microbatch
            for micro, (samples, gens, decisions) in iter_batches(train, plan, config, optim.update):
                # Uneven elastic tails have unequal microbatch counts: no collective here.
                if rank == 0:
                    control.phase('training', optim.update)
                encoded = encode_microbatch(runtime, samples, gens, decisions, replace(config, microbatch=len(micro)))
                loss, parts = runtime.loss(encoded)
                optim.backward_samples(loss, len(micro))
                local_loss += loss.detach() * len(micro)
                values = torch.stack([part.detach() for part in parts]) * len(micro)
                local_parts = values if local_parts is None else local_parts + values
                del encoded, loss, parts, samples, gens, decisions
        stats = optim.step()
        row = {'step': optim.update, 'world': world, 'rank': rank, 'global_cursor': sampler.cursor,
               'local_samples': sum(map(len, plan)), 'microbatch_sizes': list(map(len, plan)),
               'global_batch': 1024, 'local_loss_sum': float(local_loss),
               'objective_parts_mean': None if local_parts is None else (local_parts/sum(map(len,plan))).tolist(),
               'objective_parts_order': ['depth_flow', 'action_flow', 'depth_anchor', 'action_anchor'],
               'peak_allocated': torch.cuda.max_memory_allocated(), 'peak_reserved': torch.cuda.max_memory_reserved(), 'seconds': time.monotonic() - start, **stats}
        with (Path(a.attempt) / f'updates_rank{rank}.jsonl').open('a') as f:
            f.write(json.dumps(row) + '\n')
        if rank == 0:
            print(json.dumps(row), flush=True)
        if optim.update % 5 == 0 and not checkpoint():
            break
        if optim.update % a.validate_every == 0:
            validate()
    if rank == 0:
        control.phase('finished', optim.update)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
