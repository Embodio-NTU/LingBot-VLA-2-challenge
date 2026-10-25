"""Export an immutable evaluation snapshot from a committed checkpoint.

`evaluation/verify_snapshot.py` is the consumer and the specification; this is
its in-repo producer, so a new run is evaluable end to end without the external
operations copy. Nothing frozen and no optimizer state is exported: the snapshot
is the FP32 masters plus enough identity to prove which run and update they came
from.

Through `convex_replace_v2` those masters are the adapter alone and the snapshot
is one 13MiB file. `segment_residual_v3` finetunes the LingBot prefix, so its
masters also carry 4.47e9 parameters under the `prefix.` namespace; those go to a
second file (`prefix_finetuned.pt`, ~17.9GiB) and are declared in the provenance,
because a reader that treated such a snapshot as adapter-only would evaluate a
different model than the one that was trained.

The masters are copied verbatim, so `verify_snapshot --committed <checkpoint>`
can assert bitwise equality against the source. Existing snapshot directories
are never overwritten.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import torch

from s1_elastic import GLOBAL_BATCH, CheckpointStore, atomic_json
from s1_logic import sha256
from s1_optim import PREFIX_NAMESPACE
from s1_port import TOPOLOGY_V1, TOPOLOGY_V3, trainable_names

EXPORT_FORMAT = 'lingbot_s1_eval_adapter_fp32_v1'
# The finetuned LingBot prefix, when there is one. It is a SEPARATE file because
# it is ~17.9GiB of FP32 masters against the adapter's 13MiB: bundling them would
# make every reader of the adapter pay for the prefix, and `verify_snapshot`
# hashes whole files.
PREFIX_EXPORT_FORMAT = 'lingbot_s1_eval_prefix_fp32_v1'
PREFIX_FILE = 'prefix_finetuned.pt'


def export(store, checkpoint, out):
    manifest = store.verify(checkpoint)
    if manifest['format']=='port_v3_split_resume_v1':
        from s1_split_v3 import read_state
        state=read_state(checkpoint,manifest,model_only=True)
    else:
        state=store.read_state(checkpoint)
    return export_verified_state(store.root/'base.json',checkpoint/'manifest.json',
                                 checkpoint/'COMPLETE.json',state,out,checkpoint.name)


def export_verified_state(base_path,manifest_path,marker_path,state,out,checkpoint_name):
    """Shared producer after local checkpoint or transport verification."""
    base_path,manifest_path,marker_path=map(Path,(base_path,manifest_path,marker_path))
    base=json.loads(base_path.read_text());manifest=json.loads(manifest_path.read_text())
    marker=json.loads(marker_path.read_text());out=Path(out)
    if (marker['manifest_sha256']!=sha256(manifest_path) or manifest['base_sha256']!=sha256(base_path)
            or manifest['run_id']!=base['run_id']):
        raise ValueError('Verified export metadata binding differs')
    config=base['provenance']['config'];topology=config.get('topology',TOPOLOGY_V1)
    optim = state['optim']
    if optim['microstep'] or optim['update'] != manifest['step']:
        raise ValueError('Checkpoint is not the committed update boundary')
    if optim['config'] != config:
        raise ValueError('Checkpoint config differs from the run base')
    if state['sampler']['cursor'] != manifest['step'] * GLOBAL_BATCH:
        raise ValueError('Sampler/update disagreement')
    master = optim['master']
    # Under `segment_residual_v3` with the prefix unfrozen the masters are no
    # longer only the adapter: 4.47e9 of them live under the `prefix.` namespace.
    # They are split here rather than refused, because they are the larger half of
    # the trained function and an export that silently dropped them would produce
    # a snapshot that loads and evaluates as something else.
    prefix = {n[len(PREFIX_NAMESPACE):]: v for n, v in master.items() if n.startswith(PREFIX_NAMESPACE)}
    adapter = {n: v.detach().cpu().float().clone() for n, v in master.items()
               if not n.startswith(PREFIX_NAMESPACE)}
    if set(adapter) != trainable_names(topology, 40, config.get('segment_rank', 0)):
        raise ValueError('Masters are not the declared trainable set for ' + topology)
    if bool(prefix) != bool(config.get('prefix_trainable')):
        raise ValueError('Prefix masters disagree with the run config')
    for name, value in adapter.items():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError('Invalid master tensor: ' + name)
    provenance = {'run_id': base['run_id'], 'optimizer_step': manifest['step'],
                  'global_cursor': manifest['step'] * GLOBAL_BATCH,
                  'world_at_checkpoint': manifest['world'],
                  'source_checkpoint': checkpoint_name,
                  'source_state_sha256': manifest['files'].get('state.pt', {}).get('sha256'),
                  'source_payload_sha256': {n: v['sha256'] for n, v in manifest['files'].items()},
                  'base_sha256': manifest['base_sha256'], 'topology': topology,
                  'parameters': sum(v.numel() for v in adapter.values()),
                  'tensors': len(adapter), 'optimizer_included': False,
                  'frozen_weights_included': False,
                  # Literally true in both cases: nothing FROZEN is ever copied.
                  # What a v3 export adds is a finetuned -- and therefore no longer
                  # frozen -- prefix, declared separately so a reader can tell an
                  # adapter-only snapshot from one that also replaces the VLM.
                  'prefix_finetune_included': bool(prefix),
                  'prefix_tensors': len(prefix),
                  'prefix_parameters': sum(v.numel() for v in prefix.values()),
                  'note': 'Adapter-only snapshot; the frozen Star release and LingBot '
                          'prefix are referenced by base.json hashes, never copied.'
                          if not prefix else
                          'Adapter plus finetuned LingBot prefix; the frozen Star release '
                          'and the prefix\'s untrained weights are referenced by base.json '
                          'hashes, never copied.'}
    payload = {'format': EXPORT_FORMAT, 'adapter': adapter, 'config': config,
               'provenance': provenance, 'optimizer_step': manifest['step'],
               'topology': topology}
    if topology != TOPOLOGY_V1:
        from s1_split import inference_state
        inference = state.get('inference', inference_state(config, manifest['step']))
        if inference != inference_state(config, manifest['step']):
            raise ValueError('Saved checkpoint gain is not its schedule position')
        payload.update({k: inference[k] for k in ('gain', 'gate_offset', 'gain_semantics', 'schedule_update')})
    out.mkdir(parents=True, exist_ok=False)
    atomic_json(out / 'provenance.json', provenance)
    atomic_json(out / 'config_snapshot.json', config)
    shutil.copyfile(base_path, out / 'base.json')
    shutil.copyfile(manifest_path, out / 'source_checkpoint_manifest.json')
    shutil.copyfile(marker_path, out / 'source_checkpoint_COMPLETE.json')
    with (out / 'adapter_model.pt').open('xb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    files = ['adapter_model.pt', 'provenance.json', 'config_snapshot.json', 'base.json',
             'source_checkpoint_manifest.json', 'source_checkpoint_COMPLETE.json']
    if prefix:
        # Not cloned: these masters are already FP32 CPU tensors and there are
        # ~17.9GiB of them, so a defensive copy would double the peak host
        # footprint of the export for no gain -- `state` is discarded right after.
        for name, value in prefix.items():
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError('Invalid prefix master tensor: ' + name)
        with (out / PREFIX_FILE).open('xb') as f:
            torch.save({'format': PREFIX_EXPORT_FORMAT,
                        # Stored WITHOUT the `prefix.` namespace, so the keys load
                        # straight into FrozenPrefix.trainable_named() at eval.
                        'prefix': {n: v.detach().cpu() for n, v in prefix.items()},
                        'config': config, 'provenance': provenance,
                        'optimizer_step': manifest['step'], 'topology': topology,
                        'adapter_model_sha256': sha256(out / 'adapter_model.pt')}, f)
            f.flush()
            os.fsync(f.fileno())
        files.append(PREFIX_FILE)
    atomic_json(out / 'snapshot_manifest.json',
                {'format': EXPORT_FORMAT, 'run_id': base['run_id'], 'optimizer_step': manifest['step'],
                 'topology': topology, 'prefix_finetune_included': bool(prefix),
                 'prefix_format': PREFIX_EXPORT_FORMAT if prefix else None,
                 'files': {name: {'bytes': (out / name).stat().st_size, 'sha256': sha256(out / name)}
                           for name in files}})
    atomic_json(out / 'COMPLETE.json',
                {'snapshot_manifest_sha256': sha256(out / 'snapshot_manifest.json')})
    return provenance


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True, help='Owned elastic run root')
    p.add_argument('--out', required=True, help='New snapshot directory; must not exist')
    p.add_argument('--checkpoint', help='Checkpoint directory name; default: latest valid')
    a = p.parse_args()
    store = CheckpointStore(a.run)
    checkpoint = store.root / a.checkpoint if a.checkpoint else store.latest()
    if checkpoint is None:
        raise RuntimeError('No valid checkpoint in the run')
    out = Path(a.out)
    provenance = export(store, Path(checkpoint), out)
    # Verify through the consumer, including bitwise master equality.
    import sys
    sys.path.insert(0, str(Path(__file__).parent / 'evaluation'))
    from verify_snapshot import verify_snapshot
    _, report = verify_snapshot(out, committed=checkpoint)
    print(json.dumps({'provenance': provenance, 'verification': report}, indent=2))


if __name__ == '__main__':
    main()
