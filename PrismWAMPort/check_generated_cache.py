"""Check an explicit raw recipe through the real S1 reader, optionally its model.

Select only fully receipted episodes. This bounded compatibility manifest is
not the full task-stratified development split. No optimizer updates occur.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from s1_data import CleanWindows, RELEASE
from s1_logic import S1Config, generator, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--depth-root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--prefix-export')
    a = p.parse_args()
    root, depth, out = Path(a.root), Path(a.depth_root), Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    recipe_hash = sha256(depth/'recipe.json')
    selected = sorted(depth.glob('*/episode*.json'))[:4]
    if len(selected) != 4:
        raise ValueError('Need four fully receipted episodes')
    records = []
    for i, receipt in enumerate(selected):
        row = json.loads(receipt.read_text())
        assert row['recipe_sha256'] == recipe_hash
        source = root/'data/official_clean/extracted'/row['task']/'aloha-agilex_clean_50'
        record = dict(task=row['task'], episode=row['episode'], phase='aloha-agilex_clean_50',
                      split='val' if i == 3 else 'train',
                      path=str(source/'data'/f"episode{row['episode']}.hdf5"),
                      instruction_path=str(source/'instructions'/f"episode{row['episode']}.json"),
                      depth_path=str(receipt.with_suffix('.pt')))
        record.update({key+'_sha256': sha256(record[key]) for key in ('path','instruction_path','depth_path')})
        assert record['path_sha256'] == row['source_sha256']
        assert record['depth_path_sha256'] == row['output_sha256']
        records.append(record)
    manifest = out/'manifest.json'
    manifest.write_text(json.dumps(dict(revision=RELEASE, approved_raw_recipe_sha256=recipe_hash,
        development_split='bounded compatibility only: three train / one held-out episode', episodes=records), indent=2))
    dataset = CleanWindows(manifest, 'train', str(root/'reference/robotwin'))
    validation = CleanWindows(manifest, 'val', str(root/'reference/robotwin'))
    report = dict(status='RUNNING', recipe_sha256=recipe_hash, manifest_sha256=sha256(manifest),
                  diagnostic_override=False, train_episodes=len(dataset.records),
                  val_episodes=len(validation.records), windows=[])
    samples = [dataset.get(i, generator(7), True, False) for i in (0, dataset.records[0]['length']-1)]
    for sample in samples:
        assert all(torch.isfinite(sample[k]).all() for k in ('history','depth','condition','actions','state'))
        report['windows'].append(dict(identity=sample['identity'],
            shapes={k:list(sample[k].shape) for k in ('history','current_rgb','depth','condition','actions','state')},
            valid_actions=int(sample['action_valid'].sum()), valid_depth_frames=int(sample['depth_valid'].sum())))
    assert report['windows'][-1]['valid_actions'] == 0
    assert report['windows'][-1]['valid_depth_frames'] == 1
    if a.prefix_export:
        from s1_runtime import S1Runtime
        from s1_optim import checked_trainables
        os.environ['PRISMWAM_WEIGHTS_ROOT'] = str(root/'weights')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        runtime = S1Runtime(root, a.prefix_export, 'cuda:0')
        named = checked_trainables(runtime.adapter, runtime.model, runtime.prefix)
        report['actual_model'] = []
        for sample in samples:
            decisions = {k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
            encoded = runtime.encode(sample, generator(17), decisions, S1Config())
            loss, parts = runtime.loss(encoded)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in named.values())
            assert all(p.grad is None for p in runtime.prefix.parameters())
            assert all(p.grad is None for p in runtime.model.parameters() if not p.requires_grad)
            report['actual_model'].append(dict(identity=sample['identity'], loss=float(loss.detach()),
                parts=[float(x.detach()) for x in parts], adapter_gradients_finite=True, frozen_gradients_absent=True))
            for parameter in named.values(): parameter.grad = None
            del encoded, loss, parts
        report['optimizer_updates'] = 0
        from s1_monitor import evaluate
        report['monitoring_diagnostic'] = evaluate(runtime, validation, S1Config(), indices=[0])
        report['text_cache'] = dict(device='cpu',bytes=runtime.text_cache.bytes,max_bytes=runtime.text_cache.max_bytes)
    report['status'] = 'PASS_GENERATED_CACHE_MODEL' if a.prefix_export else 'PASS_GENERATED_CACHE_READER'
    (out/'receipt.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
