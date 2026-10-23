"""GPU smoke of the step900 fixes on the real S1Runtime (no optimizer step, no data written).

Builds one S1 window in the CleanWindows layout from a calibration render
(RGB, RGB-derived teacher depth, joint vectors; GT depth is not read) and checks:
  1. a fresh adapter reproduces original Star exactly: anchor terms are 0;
  2. one backward under the fix config gives finite, nonzero adapter gradients
     while the teacher-depth flow term carries zero weight;
  3. with the trained step-900 adapter, the action deviation from original Star
     with and without the LoRA bound.
"""
import argparse, json, os, sys
from dataclasses import replace
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--frames', type=Path, required=True)
p.add_argument('--teacher', type=Path, required=True)
p.add_argument('--config', type=Path, required=True)
p.add_argument('--instruction', required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
r = a.root
sys.path[:0] = [str(r), str(r / 'PrismWAMPort'), str(r / 'PrismWAM/src')]
os.environ.update(PRISMWAM_WEIGHTS_ROOT=str(r / 'weights'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false')
import numpy as np, torch
from s1_logic import S1Config, generator
from s1_data import mosaic, CAMERAS
from s1_runtime import S1Runtime
from s1_optim import checked_trainables
from verify_snapshot import load_into_adapter

report = {'status': 'RUNNING', 'ground_truth_depth_read': False}


def save():
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2))


def window():
    z, tz = np.load(a.frames), np.load(a.teacher)
    frames = sorted({int(k.split('/')[0][1:]) for k in z.files}, key=int)
    if len(frames) < 9:
        raise ValueError('Need nine frames for the depth window')
    rgb = torch.stack([torch.stack([torch.from_numpy(z[f'f{f}/{c}/rgb']).permute(2, 0, 1) for f in frames[:5]])
                       for c in CAMERAS])
    depth = torch.stack([torch.stack([torch.from_numpy(tz[f'f{f}/{c}/teacher_m']).float() for f in frames[:9]])
                         for c in CAMERAS]).nan_to_num(1.5).clamp(.001, 1.5)
    joints = torch.from_numpy(np.stack([z[f'f{f}/joint_action/vector'] for f in frames])).float()
    actions = torch.cat([joints[1:], joints[-1:].expand(33 - len(frames), -1)])[:32]
    return {'history': mosaic([x.float() / 127.5 - 1 for x in rgb]), 'current_rgb': rgb[:, -1],
            'depth': mosaic([x[:, None] / 1.5 * 2 - 1 for x in depth]),
            'condition': mosaic([x[None] / 1.5 * 2 - 1 for x in depth[:, :1]])[:, 0],
            'actions': actions, 'state': joints[0], 'instruction': a.instruction,
            'depth_valid': torch.ones(9, dtype=torch.bool), 'action_valid': torch.ones(32, dtype=torch.bool),
            'identity': [a.frames.parent.name, 0, 0]}


try:
    config = S1Config(**json.loads(a.config.read_text()))
    report['config'] = config.as_dict()
    runtime = S1Runtime(r, r / 'prefix10500', 'cuda:0', config=config,
                        optimize_vae_channels_last=config.vae_channels_last)
    named = checked_trainables(runtime.adapter, runtime.model, runtime.prefix)
    sample = window()
    none = {k: torch.zeros(1, dtype=torch.bool) for k in ('photo', 'style', 'clip', 'text', 'edge')}
    every = {k: torch.ones(1, dtype=torch.bool) for k in none}
    floats = lambda parts: [float(x.detach()) for x in parts]

    # 1. Fresh adapter: adapted == original Star bit for bit, so the anchor is exactly 0.
    with torch.no_grad():
        loss, parts = runtime.loss(runtime.encode(sample, generator(7), none, config))
    report['fresh_no_dropout'] = {'parts': floats(parts), 'anchor_exact_zero': floats(parts[2:]) == [0., 0.]}
    with torch.no_grad():
        _, parts = runtime.loss(runtime.encode(sample, generator(7), every, config))
    report['fresh_all_dropouts'] = {'parts': floats(parts)}
    save()

    # 2. One real backward under the fix config, from a nonzero gate.
    with torch.no_grad():
        for layer in runtime.adapter.layers:
            layer.theta.fill_(.1)
    torch.cuda.reset_peak_memory_stats()
    loss, parts = runtime.loss(runtime.encode(sample, generator(8), none, config))
    loss.backward()
    grads = {n: p.grad for n, p in named.items()}
    report['backward'] = {
        'loss': float(loss), 'parts': floats(parts),
        'expected_total': config.lambda_action * float(parts[1]) + config.anchor_action * float(parts[3]),
        'all_finite': all(g is not None and bool(torch.isfinite(g).all()) for g in grads.values()),
        'nonzero_families': {f: any(float(g.abs().max()) > 0 for n, g in grads.items() if f in n)
                             for f in ('projection', 'theta', 'vlm_k', 'vlm_v')},
        'peak_memory_gib': torch.cuda.max_memory_allocated() / 1024 ** 3}
    for p_ in named.values():
        p_.grad = None
    save()

    # 3. Trained step-900 adapter: deviation from Star with and without the bound.
    payload = torch.load(r / 'snapshot900/adapter_model.pt', map_location='cpu', weights_only=True)
    report['step900_load'] = load_into_adapter(runtime.adapter, payload)
    runtime.config = replace(config, anchor_depth=0., anchor_action=0.)
    report['step900'] = {}
    for bound in (None, 1.0, 0.5):
        for layer in runtime.adapter.layers:
            layer.lora_bound = bound
        rows = []
        for seed in (11, 12, 13):
            with torch.no_grad():
                _, parts = runtime.loss(runtime.encode(sample, generator(seed), none, config), report_anchor=True)
            rows.append(floats(parts))
        report['step900'][str(bound)] = {'action_deviation_from_star': [x[3] for x in rows],
                                         'depth_deviation_from_star': [x[2] for x in rows],
                                         'action_flow': [x[1] for x in rows]}
        save()
    report['status'] = 'OK'
except BaseException as e:
    import traceback
    report.update(status='FAILED', error=repr(e), traceback=traceback.format_exc())
    raise
finally:
    save()
    print(json.dumps(report, indent=2), flush=True)
