"""Compare actual collated fields across remote workers before training."""
import argparse
import json
from pathlib import Path

import torch

from History.dataset import HistoryDataset
from History.offline_probes import training_arguments, training_config
from History.paired10500.sampling import HierarchicalSampler
from History.probes import isolated_rng
from History.state_audit import fingerprint


def main(args):
    from lingbotvla.data import VLADataCollatorWithPacking, build_vla_dataset
    from lingbotvla.models import build_processor
    arguments = training_arguments(args.config)
    arguments.data.chunk_size = arguments.train.chunk_size
    config, _ = training_config(arguments)
    processor = build_processor(arguments.model.tokenizer_path)
    original = build_vla_dataset(dataset_config=arguments.data, model_config=arguments.model,
        config=config, processor=processor, use_depth_align=bool(arguments.train.align_params))
    dataset = HistoryDataset(original, arguments.train.history_sidecars)
    dataset.configure_augmentation_clock(42)
    dataset.augmentation_set_epoch(0)
    sampler = HierarchicalSampler(dataset, weights_path=arguments.train.task_weights,
        num_replicas=8, rank=0, shuffle=True, seed=42)
    indices, _ = sampler.indices()
    selected = indices[0:sampler.total_size:8][:16].tolist()
    with isolated_rng(42):
        batch = VLADataCollatorWithPacking()([dataset[index] for index in selected])
    if args.tensors:
        with Path(args.tensors).open('xb') as stream:
            torch.save(batch, stream)
    report = dict(indices=selected, fields={key:fingerprint(value) for key,value in batch.items()},
                  non_tensor={key:repr(value)[:300] for key,value in batch.items() if not isinstance(value, torch.Tensor)})
    with Path(args.output).open('x') as stream:
        json.dump(report, stream, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--tensors')
    main(parser.parse_args())
