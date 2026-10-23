"""Read-only A/B: the trained step-900 adapter with and without the VLM LoRA bound.

For each bound (None = as trained) and each GT-depth observation, reports the
injected-term magnitude relative to the original text+CLIP output, and how far
the action chunk moves when the trained gates are switched on (same seed),
against original Star's own seed-to-seed spread. Applying a bound to weights
trained without one only shows how much the bound limits injection; it is not
a trained-under-bound result. Writes a JSON report; modifies nothing.

The snapshot's deployed-source hash check is skipped on purpose: the adapter
sources under test differ from the ones the snapshot was trained with.
"""
import argparse, json, os, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--obs', type=Path, nargs='+', required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--bounds', nargs='+', default=['none', '1.0', '0.5'])
p.add_argument('--seeds', type=int, nargs=2, default=[1000000, 1000001])
a = p.parse_args()
r = a.root
sys.path[:0] = [str(r), str(r / 'PrismWAMPort'), str(r / 'PrismWAM/src')]
os.environ.update(PRISMWAM_WEIGHTS_ROOT=str(r / 'weights'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
import numpy as np, torch
import verify_snapshot
from adapter import GatedCrossAttention, bounded
from prismwam.models.wan22.wan_video_dit import flash_attention

_verify = verify_snapshot.verify_snapshot
verify_snapshot.verify_snapshot = lambda root, source=None, committed=None: _verify(root, None, committed)
from s1_eval_policy import S1EvalPolicy

torch.set_num_threads(4)
a.out.mkdir(parents=True, exist_ok=True)
report = {'status': 'LOADING', 'deployed_source_check': 'skipped: sources under test differ by design'}
PROBE = {'on': False, 'ratios': []}
forward = GatedCrossAttention.forward


def probed(self, x, ctx, ctx_mask=None):
    if not PROBE['on'] or len(ctx) == 2:
        return forward(self, x, ctx, ctx_mask)
    image, text, vlm, vlm_mask = ctx[:4]
    q = self.norm_q(self.q(x))
    out = flash_attention(q, self.norm_k(self.k(text)), self.v(text), self.num_heads, ctx_mask)
    out = out + flash_attention(q, self.norm_k_img(self.k_img(image)), self.v_img(image), self.num_heads)
    k = self.norm_k_img(bounded(self.k_img(vlm), self.vlm_k(vlm), self.lora_bound))
    v = bounded(self.v_img(vlm), self.vlm_v(vlm), self.lora_bound)
    injected = (0.5 * self.theta.tanh()).to(out.dtype) * flash_attention(q, k, v, self.num_heads, vlm_mask)
    rms = lambda t: float(t.float().pow(2).mean().sqrt())
    PROBE['ratios'].append(rms(injected) / max(rms(out), 1e-9))
    return self.o(out + injected)


def rms(d):
    return float(np.sqrt((d ** 2).mean()))


def save():
    (a.out / 'report.json').write_text(json.dumps(report, indent=2))


try:
    t = time.monotonic()
    policy = S1EvalPolicy(r, r / 'snapshot900')
    report.update(status='LOADED', load_seconds=time.monotonic() - t, step=policy.receipt['step'])
    layers = list(policy.adapter.layers)
    thetas = [float(m.theta) for m in layers]
    GatedCrossAttention.forward = probed

    def predict(obs, seed, gates_on, probe=False):
        with torch.no_grad():
            for m, v in zip(layers, thetas):
                m.theta.fill_(v if gates_on else 0.)
        policy.reset(); policy.observe(**obs)
        PROBE.update(on=probe, ratios=[])
        act, _ = policy.predict(seed=seed)
        PROBE['on'] = False
        return np.asarray(act, dtype=np.float64)

    results = {}
    for path in a.obs:
        x = np.load(path, allow_pickle=True)
        obs = dict(rgb=x['rgb'], intrinsics=x['intrinsics'], state=x['state'],
                   instruction=str(x['instruction']), step=0, depth_m=x['depth_m'])
        s0, s1 = a.seeds
        star = predict(obs, s0, False)
        row = {'star_seed_to_seed_rms': rms(star - predict(obs, s1, False)), 'bounds': {}}
        for name in a.bounds:
            bound = None if name == 'none' else float(name)
            for m in layers:
                m.lora_bound = bound
            gated = predict(obs, s0, True, probe=True)
            ratios = np.array(PROBE['ratios'])
            row['bounds'][name] = {'injected_over_out_median': float(np.median(ratios)),
                                   'injected_over_out_max': float(ratios.max()),
                                   'gated_vs_star_same_seed_rms': rms(gated - star),
                                   'gated_vs_star_ratio_to_star_noise': rms(gated - star) / row['star_seed_to_seed_rms']}
        for m in layers:
            m.lora_bound = None
        results[path.parent.name] = row
        report['observations'] = results
        save()
    report['status'] = 'OK'
except BaseException as e:
    import traceback
    report.update(status='FAILED', error=repr(e), traceback=traceback.format_exc())
    raise
finally:
    save()
    print(json.dumps(report, indent=2), flush=True)
