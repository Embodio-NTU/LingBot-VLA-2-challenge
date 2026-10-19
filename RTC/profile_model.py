"""Real model kernel regression, gradient boundaries and repeat-call profiling."""
import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch

from RTC.chunks import ActionCodec, align_remaining
from RTC.runtime import load_baseline, model_inputs, sha
from RTC.sampler import RTCConfig, denoise, overlap_weights, sample_actions


def main(a):
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=False)
    base = load_baseline(a.deployment, a.source)
    codec = ActionCodec(base.vla.feature_transform, sha(Path(a.deployment)/'configs/robotwin_norm.json'))
    # Synthetic images test kernels/resources only, never the real-pair gate.
    raw = {'observation.images.cam_high': np.zeros((256, 256, 3), dtype=np.uint8),
           'observation.images.cam_left_wrist': np.zeros((256, 256, 3), dtype=np.uint8),
           'observation.images.cam_right_wrist': np.zeros((256, 256, 3), dtype=np.uint8),
           'observation.state': np.zeros(14, dtype=np.float32), 'task': 'Click the bell.'}
    applied = base._prepare_model_input(raw)
    inputs = model_inputs(base, applied)
    noise = torch.randn((1, 50, 55), generator=torch.Generator().manual_seed(0)).cuda().bfloat16()
    def run(kind, target=None, weights=None, audit=False):
        rows = [] if audit else None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if kind in ('upstream', 'upstream_grad'):
            predict = base.vla.model.predict_velocity
            def grad_velocity(state, pad, cache, x, t, **kw):
                with torch.enable_grad():
                    return predict(state, pad, cache, x.detach().requires_grad_(True), t, **kw).detach()
            if kind == 'upstream_grad':
                base.vla.model.predict_velocity = grad_velocity
            with torch.no_grad():
                try:
                    result = base.vla.model.sample_actions(**inputs, noise=noise.clone())
                finally:
                    base.vla.model.predict_velocity = predict
        else:
            result = sample_actions(base.vla.model, **inputs, noise=noise.clone(),
                                    grad_kernel=kind in ('grad_zero', 'rtc'),
                                    beta=5 if kind == 'rtc' else 0, target=target,
                                    weights=weights, active_mask=codec.active_mask, records=rows)
        torch.cuda.synchronize()
        stats = dict(kind=kind, seconds=time.perf_counter()-start,
                     peak_allocated=torch.cuda.max_memory_allocated(),
                     peak_reserved=torch.cuda.max_memory_reserved(),
                     allocated=torch.cuda.memory_allocated(), steps=rows)
        return result, stats
    # The reviewed inference-only Robby MoE is not bitwise repeatable even
    # against itself. Keep that path as baseline; verify integration exactly
    # by replaying its measured velocity trace and compare the *same* gradient
    # dispatch against the unchanged upstream Euler loop independently.
    trace = []
    predict = base.vla.model.predict_velocity
    def capture(*args, **kw):
        v = predict(*args, **kw)
        trace.append((args[3].detach().clone(), args[4].detach().clone(), v.detach().clone()))
        return v
    base.vla.model.predict_velocity = capture
    try:
        upstream, u = run('upstream')
    finally:
        base.vla.model.predict_velocity = predict
    index = 0
    def replay(x, t):
        nonlocal index
        old_x, old_t, v = trace[index]
        assert torch.equal(x, old_x) and torch.equal(t, old_t), 'Euler input/grid mismatch'
        index += 1
        return v
    replayed = denoise(replay, noise, 10)
    assert index == len(trace) and torch.equal(upstream, replayed), 'fast-path Euler replay mismatch'
    original, o = run('original', audit=True)
    upstream_grad, ug = run('upstream_grad')
    grad_zero, gz = run('grad_zero', audit=True)
    assert torch.equal(upstream_grad, grad_zero), 'same-kernel upstream zero guidance bitwise mismatch'
    same, _ = run('grad_zero')
    assert torch.equal(grad_zero, same), 'same grad kernel not deterministic'
    delta = (original-grad_zero).abs().float()
    bound = 2**-7*torch.maximum(torch.ones_like(original.float()), original.float().abs())
    mask = codec.active_mask.to('cuda')
    cross = dict(passed=bool((delta[..., mask] <= bound[..., mask]).all()),
                 max_abs=float(delta[..., mask].max()), mean_abs=float(delta[..., mask].mean()),
                 above_bound=int((delta[..., mask] > bound[..., mask]).sum()))
    target, _ = align_remaining(original, 20)
    weights = overlap_weights(50, 20, mask, RTCConfig())
    same_target, _ = run('grad_zero', target=target, weights=weights)
    assert torch.equal(grad_zero, same_target), 'zero guidance depends on target'
    guided, r = run('rtc', target=target, weights=weights, audit=True)
    assert all(p.grad is None and not p.requires_grad for p in base.vla.parameters())
    assert not guided.requires_grad
    report = dict(zero_guidance_bitwise=True, fast_euler_replay_bitwise=True,
                  same_grad_kernel_bitwise=True, zero_target_independent=True,
                  fast_dispatch_repeatable=False, cross_kernel=cross,
                  initial_runs=[u, o, ug, gz, r], profiles=[], memory=[])
    def save():
        (output/'report.json').write_text(json.dumps(report, indent=2))
    save()
    # Warmup precedes the measured repetitions; keep no live result graphs.
    for kind in ('original', 'grad_zero', 'rtc'):
        for i in range(2+a.repeats):
            z, stat = run(kind, target=target, weights=weights)
            del z
            if i >= 2:
                report['profiles'].append(stat)
        save()
    for i in range(a.memory_repeats):
        z, stat = run('rtc', target=target, weights=weights)
        del z
        gc.collect()
        report['memory'].append(dict(iteration=i, allocated=torch.cuda.memory_allocated()))
        if i%10 == 0:
            print('MEMORY', i, report['memory'][-1], flush=True)
            save()
    if len(report['memory']) >= 10:
        values = [x['allocated'] for x in report['memory'][5:]]
        # Live allocations must stabilize; a small allowance covers allocator
        # bookkeeping, not a per-call graph. Reserved memory is separate.
        report['memory_stable'] = max(values)-min(values) <= 1024*1024
        assert report['memory_stable'], 'repeat-call live allocations grew'
    save()
    print('PROFILE_COMPLETE', output, cross, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--deployment', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--memory-repeats', type=int, default=100)
    main(p.parse_args())
