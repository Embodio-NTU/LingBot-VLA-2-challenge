"""Read-only verification of the complete10500 bootstrap and its visual recipe."""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import yaml

from History.state_audit import fingerprint


def audit(checkpoint, config):
    checkpoint = Path(checkpoint)
    template = yaml.safe_load(Path(config).read_text())
    report = dict(checkpoint=str(checkpoint), parts={}, ranks=[])
    for part in ('model', 'optimizer'):
        reader = dcp.FileSystemReader(checkpoint / part)
        metadata = reader.read_metadata()
        paths = {storage.relative_path for storage in metadata.storage_data.values()}
        if any(not (checkpoint / part / path).is_file() or (checkpoint / part / path).stat().st_size == 0 for path in paths):
            raise ValueError('Missing/empty checkpoint shards')
        report['parts'][part] = dict(shards=len(paths), entries=len(metadata.state_dict_metadata))
    files = sorted((checkpoint / 'extra_state').glob('*.pt'))
    if len(files) != 8:
        raise ValueError('Expected eight rank extra states')
    for path in files:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved['global_step'] != 10500 or saved['lr_scheduler']['last_epoch'] != 10500:
            raise ValueError('Bootstrap must be10500 including scheduler')
        if saved['input_perturbation'] != template['train']['input_perturbation']:
            raise ValueError('Input embedding config differs from10500')
        if saved['input_mixture'] != template['data']['aug']['mixture']:
            raise ValueError('Visual gate recipe differs from10500')
        required = ('torch_rng_state', 'cuda_rng_state', 'python_rng_state', 'numpy_rng_state', 'train_dataloader')
        if any(key not in saved for key in required):
            raise ValueError('Missing full RNG/data state')
        report['ranks'].append(dict(file=path.name, step=saved['global_step'],
            lr=saved['lr_scheduler']['_last_lr'], hashes={key:fingerprint(saved[key]) for key in required}))
    report['passed'] = True
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.checkpoint, args.config), indent=2))
