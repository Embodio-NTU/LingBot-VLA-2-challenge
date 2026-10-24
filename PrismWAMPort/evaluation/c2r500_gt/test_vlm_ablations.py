"""No-GPU tests for the ablation span arithmetic, mask narrowing and T5 splice.

Run from this directory. The prefix-layout cases need the formal-10500
training source; point them at it with either

    LINGBOT_SOURCE=<reference>/formal-10500-utils/training-source
    PYTHONPATH=<reference>/formal-10500-utils/training-source

and they are skipped when neither resolves. `utils.py` is loaded by file path
when the package import fails, because `lingbotvla/__init__` pulls in the full
transformers stack that only the evaluation node has.
"""
import os
from pathlib import Path

import pytest

from ablation_logic import (condition_token_count, deviation_stats, kept_positions,
                           load_bearing_verdict, payload_variants, prefix_spans)

np = pytest.importorskip('numpy')

LIVE_FLAGS = dict(num_task_tokens=8, use_depth_align=True, use_future_depth=True,
                  use_future_video=True, use_future_video_cls=False,
                  use_future_video_patch=True, future_video_share_future_depth_query=True)

RELATIVE_UTILS = 'lingbotvla/models/vla/lingbot_vla/utils.py'


def source_utils():
    """The frozen source's own prefix-layout helper, however it is reachable."""
    try:
        import lingbotvla.models.vla.lingbot_vla.utils as utils
        return utils
    except Exception:
        pass
    import importlib.util
    roots = [os.environ.get('LINGBOT_SOURCE'), *os.environ.get('PYTHONPATH', '').split(os.pathsep)]
    for root in roots:
        if not root:
            continue
        path = Path(root) / RELATIVE_UTILS
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location('lingbot_prefix_utils_under_test', path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            pytest.skip(f'{path} is not importable standalone: {e!r}')
        return module
    pytest.skip(f'Set LINGBOT_SOURCE or PYTHONPATH to a tree containing {RELATIVE_UTILS}')


def live_spans():
    """286 = 198 patch + 72 language + 16 query, straight from the source helper."""
    query = source_utils().prefix_query_token_spans(prefix_len=286, **LIVE_FLAGS)
    return prefix_spans(286, 72, query), query


def test_live_layout_matches_the_review_split():
    spans, query = live_spans()
    assert query == {'current_depth': (270, 278), 'future_depth': (278, 286)}
    assert spans == {'patch': (0, 198), 'language': (198, 270),
                     'current_depth': (270, 278), 'future_depth': (278, 286)}


def test_payload_subset_sizes_are_286_88_16_72_198():
    spans, _ = live_spans()
    sizes = {name: condition_token_count(spans, keep)
             for name, keep in payload_variants(spans).items()}
    assert sizes == {'payload_all286': 286, 'payload_lang_query88': 88, 'payload_query16': 16,
                     'payload_lang72': 72, 'payload_patch198': 198}


def test_shared_future_video_query_does_not_add_a_segment():
    """share_future_depth_query=True is why the tail is 16 and not 24 tokens."""
    separate = source_utils().prefix_query_token_spans(
        prefix_len=294, **{**LIVE_FLAGS, 'future_video_share_future_depth_query': False})
    assert set(separate) == {'current_depth', 'future_video', 'future_depth'}


def test_prefix_spans_rejects_a_non_partition():
    with pytest.raises(ValueError):           # queries are not the prefix tail
        prefix_spans(300, 72, {'future_depth': (278, 286)})
    with pytest.raises(ValueError):           # language would eat the whole prefix
        prefix_spans(286, 286, {'future_depth': (278, 286)})
    with pytest.raises(ValueError):
        prefix_spans(286, 72, {})


def test_kept_positions_cover_exactly_the_named_segments():
    spans = {'patch': (0, 198), 'language': (198, 270), 'current_depth': (270, 278),
             'future_depth': (278, 286)}
    assert kept_positions(spans, ['language']) == list(range(198, 270))
    assert kept_positions(spans, ['language', 'current_depth', 'future_depth']) == list(range(198, 286))
    assert kept_positions(spans, ['patch']) == list(range(198))
    assert len(kept_positions(spans, ['current_depth', 'future_depth'])) == 16


def gate_control():
    """`s1_port` loaded by file path, for the real `GateControl`.

    Same reason as `source_utils`: this directory is also deployed standalone on
    the evaluation node, so `import s1_port` cannot be assumed to resolve. Using
    the real class rather than a stub is the point -- the harness has to keep
    working on a `convex_replace_v2` snapshot, whose gate parameter is not named
    `theta` and which carries a scheduled gain besides.
    """
    import importlib.util
    path = Path(__file__).resolve().parents[2] / 's1_port.py'
    if not path.exists():
        pytest.skip('s1_port.py is not reachable from this checkout')
    spec = importlib.util.spec_from_file_location('s1_port_under_test', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- the two runtime seams, exercised without the model -----------------------
def make_seams(topology='lora_residual_v1'):
    """Lift the real Seams class out of the script, bypassing its argparse+CUDA top level.

    The class body is executed verbatim, so these tests exercise the same code
    the evaluation node runs; only `adapter_module` and `report` are stubbed.
    The adapter stub subclasses the real `GateControl`, so the gate handling
    under test is the adapter's own, for either topology.
    """
    torch = pytest.importorskip('torch')
    import types
    port = gate_control()
    mod = types.ModuleType('seams_under_test')
    src = Path(__file__).with_name('diagnose_vlm_ablations.py').read_text()
    start = src.index('class Seams:')
    end = src.index('\ntry:\n', start)
    body = '\n' * src[:start].count('\n') + src[start:end]   # keep real line numbers
    calls = []
    mod.__dict__.update(torch=torch, report={},
                        adapter_module=types.SimpleNamespace(
                            predict_noise=lambda model, **kw: calls.append(kw) or kw))
    exec(compile(body, str(Path(__file__).with_name('diagnose_vlm_ablations.py')), 'exec'),
         mod.__dict__)
    mod.recorded_calls = calls
    v1 = topology == port.TOPOLOGY_V1

    class Layer:
        def __init__(self, value):
            setattr(self, 'theta' if v1 else 'gate', torch.nn.Parameter(torch.tensor(value)))
            self.gain, self.gate_offset = 0., 0. if v1 else 0.1

        def effective_gain(self):
            return (.5 * self.theta.float().tanh() if v1 else
                    port.effective_gain(self.gain, self.gate, self.gate_offset))

    class Adapter(port.GateControl):
        def __init__(self):
            self.topology, self.gain = topology, 0.
            self.layers = [Layer(0.3 + 0.01 * i) for i in range(40)]
            self.payload = lambda hidden, mask=None: (('ctx',), mask)
            if not v1:
                self.set_gain(0.9)                      # the deployed gate_target

    policy = types.SimpleNamespace(adapter=Adapter(), context=None, model=None)
    return torch, mod.Seams(policy), policy, mod


def test_payload_wrapper_only_clears_the_other_segments():
    torch, seams, _, _ = make_seams()
    full = torch.ones(1, 1, 1, 286, dtype=torch.bool)
    assert seams.payload(None, full)[1] is full          # keep_positions None == untouched
    spans = {'patch': (0, 198), 'language': (198, 270), 'current_depth': (270, 278),
             'future_depth': (278, 286)}
    seams.keep_positions = kept_positions(spans, ['language', 'current_depth', 'future_depth'])
    narrowed = seams.payload(None, full)[1]
    assert narrowed.shape == full.shape and narrowed.dtype == torch.bool
    assert not narrowed[..., :198].any() and narrowed[..., 198:].all()
    assert full.all()                                     # the original is not mutated


def test_payload_wrapper_respects_the_incoming_pad_mask():
    torch, seams, _, _ = make_seams()
    mask = torch.ones(1, 1, 1, 286, dtype=torch.bool)
    mask[..., 260:270] = False                            # padded language tail
    seams.keep_positions = list(range(198, 270))
    narrowed = seams.payload(None, mask)[1]
    assert narrowed[..., 198:260].all() and not narrowed[..., 260:].any()


def test_payload_wrapper_refuses_an_empty_key_set():
    torch, seams, _, _ = make_seams()
    mask = torch.zeros(1, 1, 1, 286, dtype=torch.bool)
    mask[..., :198] = True
    seams.keep_positions = list(range(198, 286))          # all of it masked out already
    with pytest.raises(ValueError, match='gate-zero'):
        seams.payload(None, mask)


@pytest.mark.parametrize('topology,name,gain', [('lora_residual_v1', 'theta', 0.),
                                                ('convex_replace_v2', 'gate', 0.9)])
def test_gate_zero_and_restore_are_exact(topology, name, gain):
    torch, seams, policy, _ = make_seams(topology)
    adapter = policy.adapter
    original = [float(getattr(layer, name)) for layer in adapter.layers]
    seams.set(vlm_on=False)
    assert all(float(getattr(layer, name)) == 0.0 for layer in adapter.layers)
    assert adapter.gain == 0.                       # v2: the port reverts to pure CLIP
    seams.restore_gates()
    assert [float(getattr(layer, name)) for layer in adapter.layers] == original
    assert adapter.gain == gain


def test_every_condition_starts_from_the_snapshot_gate_state():
    """`vlm_off` must not leak into whichever condition the table runs next."""
    torch, seams, policy, _ = make_seams('convex_replace_v2')
    adapter = policy.adapter
    original = [float(layer.gate) for layer in adapter.layers]
    seams.set(vlm_on=False)
    seams.set(clip_off=True)
    assert [float(layer.gate) for layer in adapter.layers] == original
    assert adapter.gain == 0.9 and all(layer.gain == 0.9 for layer in adapter.layers)
    seams.set(gain=1.)                              # the convex-port-only condition
    assert adapter.gain == 1.0 and all(layer.gain == 1.0 for layer in adapter.layers)
    assert [float(layer.gate) for layer in adapter.layers] == original
    seams.set()
    assert adapter.gain == 0.9


def test_t5_splice_replaces_text_and_preserves_the_proprio_tail():
    torch, seams, policy, _ = make_seams()
    text = torch.arange(128 * 4, dtype=torch.float32).reshape(1, 128, 4)
    proprio = torch.full((1, 1, 4), 9.0)
    context = torch.cat([text, proprio], dim=1)
    context_mask = torch.ones(1, 129, dtype=torch.bool)
    policy.context = (text, context_mask[:, :128])
    empty = torch.full((1, 3, 4), -1.0)                   # shorter than the real prompt
    policy.model = type('M', (), {'_resolve_inference_language_context':
                                  staticmethod(lambda **kw: (empty, torch.ones(1, 3, dtype=torch.bool)))})()
    import sys, types
    sys.modules.setdefault('prismwam', types.ModuleType('prismwam'))
    sys.modules.setdefault('prismwam.deployment', types.ModuleType('prismwam.deployment'))
    stub = types.ModuleType('prismwam.deployment.policy')
    stub.PROMPT_TEMPLATE = '{task}'
    sys.modules['prismwam.deployment.policy'] = stub

    spliced, spliced_mask = seams._empty_context(context, context_mask)
    assert spliced.shape == context.shape and spliced_mask.shape == context_mask.shape
    assert torch.equal(spliced[:, 128:], proprio)         # proprio tail untouched
    assert torch.equal(spliced[:, :3], empty)             # empty prompt in front
    assert (spliced[:, 3:128] == 0).all()                 # padding is zero...
    assert spliced_mask[:, :3].all() and not spliced_mask[:, 3:128].any()   # ...and masked out
    assert spliced_mask[:, 128]                           # proprio still valid
    # idempotent across the ten denoising steps
    again, _ = seams._empty_context(context, context_mask)
    assert torch.equal(again, spliced)


def test_t5_splice_rejects_a_context_with_no_proprio_tail():
    torch, seams, policy, _ = make_seams()
    text = torch.zeros(1, 128, 4)
    policy.context = (text, torch.ones(1, 128, dtype=torch.bool))
    with pytest.raises(ValueError, match='proprio tail'):
        seams._empty_context(text, torch.ones(1, 128, dtype=torch.bool))


def denoise_kwargs(torch):
    """The subset of predict_noise's keywords these ablations touch."""
    return dict(depth=torch.randn(1, 3, 16, 8, 8), depth_condition=torch.randn(1, 1, 16, 8, 8),
                context=torch.zeros(1, 129, 4), context_mask=torch.ones(1, 129, dtype=torch.bool))


def test_depth_zero_replaces_only_the_future_latents():
    torch, seams, _, mod = make_seams()
    seams.set(depth_mode='zero')
    kw = denoise_kwargs(torch)
    condition = kw['depth_condition'].clone()
    seen = seams.predict_noise(None, **kw)
    assert (seen['depth'] == 0).all()
    assert seen['depth'].shape == kw['depth'].shape
    assert torch.equal(seen['depth_condition'], condition)     # current depth untouched
    assert 'depth_clip_keep' not in seen                       # CLIP left alone


def test_depth_noise_is_fresh_per_denoising_step_and_seed_reproducible():
    torch, seams, _, mod = make_seams()
    seams.set(depth_mode='noise')
    seams.depth_noise_seed, seams.calls = 1000000, 0
    first = [seams.predict_noise(None, **denoise_kwargs(torch))['depth'].clone() for _ in range(3)]
    assert not torch.equal(first[0], first[1]) and not torch.equal(first[1], first[2])
    seams.calls = 0
    repeat = [seams.predict_noise(None, **denoise_kwargs(torch))['depth'].clone() for _ in range(3)]
    assert all(torch.equal(a, b) for a, b in zip(first, repeat))
    seams.depth_noise_seed, seams.calls = 1000001, 0
    assert not torch.equal(first[0], seams.predict_noise(None, **denoise_kwargs(torch))['depth'])


def test_clip_off_passes_a_false_keep_flag_and_nothing_else():
    torch, seams, _, mod = make_seams()
    seams.set(clip_off=True)
    seen = seams.predict_noise(None, **denoise_kwargs(torch))
    assert seen['depth_clip_keep'].dtype == torch.bool and not seen['depth_clip_keep'].any()
    assert (seen['depth'] != 0).any()                          # depth branch untouched


def test_identity_condition_forwards_the_kwargs_verbatim():
    torch, seams, _, mod = make_seams()
    seams.set()
    kw = denoise_kwargs(torch)
    seen = seams.predict_noise(None, **kw)
    assert seen.keys() == kw.keys()
    assert all(torch.equal(seen[k], kw[k]) for k in kw)


def test_unknown_depth_mode_is_rejected():
    torch, seams, _, mod = make_seams()
    seams.depth_mode = 'scramble'
    with pytest.raises(ValueError, match='Unknown depth mode'):
        seams.predict_noise(None, **denoise_kwargs(torch))


# ---- metrics ------------------------------------------------------------------
def test_deviation_stats_matches_the_gate_diagnostic_definition():
    a = np.zeros((32, 14))
    b = np.zeros((32, 14))
    b[0, 0] = 0.3
    b[5, 6] = 0.1                                          # a gripper channel
    s = deviation_stats(a, b)
    assert s['max_abs'] == pytest.approx(0.3)
    assert s['rms'] == pytest.approx(np.sqrt((0.3 ** 2 + 0.1 ** 2) / (32 * 14)))
    assert s['gripper_max_abs'] == pytest.approx(0.1)
    assert s['arm_rms'][1] == 0.0                          # right arm untouched
    with pytest.raises(ValueError):
        deviation_stats(np.zeros((32, 7)), np.zeros((32, 7)))


def test_verdict_bands_are_relative_to_the_measured_jitter():
    assert load_bearing_verdict(0.009, 0.014)['verdict'] == 'NOT_LOAD_BEARING'
    assert load_bearing_verdict(0.020, 0.014)['verdict'] == 'INDISTINCT'
    assert load_bearing_verdict(0.200, 0.014)['verdict'] == 'LOAD_BEARING'
    assert load_bearing_verdict(0.140, 0.014)['rms_over_measured_jitter'] == pytest.approx(10.0)
    with pytest.raises(ValueError):
        load_bearing_verdict(0.01, 0.0)
