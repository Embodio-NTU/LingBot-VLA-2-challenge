"""Read-only A/B diagnostic: trained gates vs zeroed gates on one GT-depth observation.

Loads the step-900 S1 eval policy, runs infer_action with the trained theta gates
and again with theta forced to 0 (which makes the gated VLM cross-attention term
vanish exactly, i.e. stock PrismWAM-Star arithmetic), and reports how far the
action chunks diverge. Also instruments the depth cross-attention to measure the
magnitude of the injected term relative to the original text+CLIP output.

Writes a JSON report. Does not modify any checkpoint or shared file.
"""
import argparse, json, os, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
p.add_argument('--obs', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--seeds', type=int, nargs='+', default=[1000000, 1000001])
a = p.parse_args()
r = a.root
sys.path[:0] = [str(r), str(r / 'PrismWAMPort'), str(r / 'PrismWAM/src')]
os.environ.update(PRISMWAM_WEIGHTS_ROOT=str(r / 'weights'), HF_HUB_OFFLINE='1',
                  TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                  PYTHONDONTWRITEBYTECODE='1')
import numpy as np, torch
from s1_eval_policy import S1EvalPolicy
from adapter import GatedCrossAttention
from prismwam.models.wan22.wan_video_dit import flash_attention

torch.set_num_threads(4)
a.out.mkdir(parents=True, exist_ok=True)
report = {'status': 'LOADING'}


def save():
    (a.out / 'report.json').write_text(json.dumps(report, indent=2))


# ---- instrumented cross-attention -------------------------------------------
PROBE = {'layers': {}, 'enabled': False}


def instrumented_forward(self, x, ctx, ctx_mask=None):
    if len(ctx) == 2:
        return GatedCrossAttention.__bases__[0].forward(self, x, ctx, ctx_mask)
    image, text, vlm, vlm_mask = ctx[:4]
    q = self.norm_q(self.q(x))
    text_out = flash_attention(q, self.norm_k(self.k(text)), self.v(text), self.num_heads, ctx_mask)
    clip_out = flash_attention(q, self.norm_k_img(self.k_img(image)), self.v_img(image), self.num_heads)
    if len(ctx) == 5:
        clip_out = clip_out * ctx[4].to(clip_out).reshape(-1, 1, 1)
    out = text_out + clip_out
    k = self.norm_k_img(self.k_img(vlm) + self.vlm_k(vlm))
    v = self.v_img(vlm) + self.vlm_v(vlm)
    extra = flash_attention(q, k, v, self.num_heads, vlm_mask)
    gate = (0.5 * self.theta.tanh()).to(out.dtype)
    injected = gate * extra
    if PROBE['enabled']:
        idx = PROBE['index'][id(self)]
        rec = PROBE['layers'].setdefault(idx, {
            'gate': float(gate), 'text_rms': [], 'clip_rms': [], 'out_rms': [],
            'extra_rms': [], 'injected_rms': [], 'rel_injected_over_out': [],
            'k_lora_frac': [], 'v_lora_frac': [],
        })
        def rms(t):
            return float(t.float().pow(2).mean().sqrt())
        rec['text_rms'].append(rms(text_out))
        rec['clip_rms'].append(rms(clip_out))
        rec['out_rms'].append(rms(out))
        rec['extra_rms'].append(rms(extra))
        rec['injected_rms'].append(rms(injected))
        rec['rel_injected_over_out'].append(rms(injected) / max(rms(out), 1e-9))
        rec['k_lora_frac'].append(rms(self.vlm_k(vlm)) / max(rms(self.k_img(vlm)), 1e-9))
        rec['v_lora_frac'].append(rms(self.vlm_v(vlm)) / max(rms(self.v_img(vlm)), 1e-9))
    return self.o(out + injected)


try:
    t = time.monotonic()
    policy = S1EvalPolicy(r, r / 'snapshot900')
    assert policy.receipt['step'] == 900
    report.update(status='LOADED', load_seconds=time.monotonic() - t,
                  step=policy.receipt['step'], gpu=policy.receipt.get('gpu'))
    save()

    layers = list(policy.adapter.layers)
    PROBE['index'] = {id(m): i for i, m in enumerate(layers)}
    thetas = [float(m.theta) for m in layers]
    import math
    report['thetas'] = {'raw': thetas,
                        'gate': [0.5 * math.tanh(v) for v in thetas]}
    GatedCrossAttention.forward = instrumented_forward

    x = np.load(a.obs, allow_pickle=True)
    obs = dict(rgb=x['rgb'], intrinsics=x['intrinsics'], state=x['state'],
               instruction=str(x['instruction']), step=0, depth_m=x['depth_m'])
    report['instruction'] = obs['instruction']

    def run(seed, probe=False):
        policy.reset()
        policy.observe(**obs)
        PROBE['enabled'] = probe
        act, metric = policy.predict(seed=seed)
        PROBE['enabled'] = False
        return np.asarray(act, dtype=np.float64), metric

    # A: trained gates
    PROBE['layers'] = {}
    A = {}
    for i, s in enumerate(a.seeds):
        act, m = run(s, probe=(i == 0))
        A[s] = act
        if i == 0:
            report['probe_gated'] = PROBE['layers']
    save()

    # B: gates forced to zero -> exact stock Star arithmetic
    with torch.no_grad():
        for m in layers:
            m.theta.zero_()
    B = {}
    for s in a.seeds:
        act, _ = run(s)
        B[s] = act
    # restore
    with torch.no_grad():
        for m, v in zip(layers, thetas):
            m.theta.fill_(v)

    def stats(u, v):
        d = u - v
        return {'max_abs': float(np.abs(d).max()),
                'rms': float(np.sqrt((d ** 2).mean())),
                'rel_rms': float(np.sqrt((d ** 2).mean()) / np.sqrt((v ** 2).mean())),
                'arm_rms': [float(np.sqrt((d[:, :7] ** 2).mean())), float(np.sqrt((d[:, 7:] ** 2).mean()))],
                'gripper_max_abs': float(np.abs(d[:, [6, 13]]).max())}

    s0, s1 = a.seeds[0], a.seeds[1]
    report['divergence'] = {
        'gated_vs_zerogate_same_seed': stats(A[s0], B[s0]),
        'gated_vs_zerogate_same_seed_2': stats(A[s1], B[s1]),
        'seed_to_seed_within_gated': stats(A[s0], A[s1]),
        'seed_to_seed_within_zerogate': stats(B[s0], B[s1]),
        'action_scale_rms': float(np.sqrt((B[s0] ** 2).mean())),
        'action_abs_max': float(np.abs(B[s0]).max()),
    }
    np.savez(a.out / 'actions.npz', **{f'gated_{s}': A[s] for s in a.seeds},
             **{f'zerogate_{s}': B[s] for s in a.seeds})
    report['status'] = 'OK'
except BaseException as e:
    import traceback
    report.update(status='FAILED', error=repr(e), traceback=traceback.format_exc())
    raise
finally:
    save()
    print(json.dumps({k: v for k, v in report.items() if k not in ('probe_gated', 'thetas')}, indent=2), flush=True)
