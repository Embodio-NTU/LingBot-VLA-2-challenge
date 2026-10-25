"""Pure helpers for the four zero-training VLM ablations. No torch model needed.

Kept separate from diagnose_vlm_ablations.py so the prefix-span arithmetic and
the T5 context splice are unit-testable on a machine without the 72 GiB stack.
"""

# Review scale: original Star's own seed-to-seed action jitter on one observation,
# docs/prismwam_s1_regression_diagnosis.md. Reported alongside the value this run
# measures on its own fixtures; never substituted for it.
STEP900_SEED_JITTER_RMS_RAD = 0.014
STEP900_SEED_JITTER_MAX_ABS_RAD = 0.051


def prefix_spans(prefix_len, lang_len, query_spans):
    """Resolve the full [start, end) segment map of the LingBot prefix.

    `query_spans` comes from the frozen source's own
    lingbotvla...utils.prefix_query_token_spans, so the query layout is never
    restated here. The image block is whatever precedes the language tokens.
    """
    if not query_spans:
        raise ValueError('Expected at least one task query segment')
    query_start = min(start for start, _ in query_spans.values())
    query_end = max(end for _, end in query_spans.values())
    if query_end != prefix_len:
        raise ValueError('Task queries must be the prefix tail')
    lang_start = query_start - lang_len
    if lang_start <= 0:
        raise ValueError('No image block left before the language tokens')
    spans = {'patch': (0, lang_start), 'language': (lang_start, query_start)}
    spans.update(query_spans)
    covered = sorted(spans.values())
    cursor = 0
    for start, end in covered:
        if start != cursor or end <= start:
            raise ValueError(f'Prefix segments are not a partition: {spans}')
        cursor = end
    if cursor != prefix_len:
        raise ValueError('Prefix segments do not cover the prefix')
    return spans


def payload_variants(spans):
    """Which prefix segments each payload-subset condition keeps.

    Named by token count so the report is readable next to the review's
    286 / 88 / 16 / 72 / 198 split.
    """
    query = [name for name in spans if name not in ('patch', 'language')]
    everything = ['patch', 'language', *query]
    variants = {
        'payload_all286': everything,
        'payload_lang_query88': ['language', *query],
        'payload_query16': list(query),
        'payload_lang72': ['language'],
        'payload_patch198': ['patch'],
    }
    for keep in variants.values():
        if not keep:
            raise ValueError('A payload subset must keep at least one segment')
        unknown = set(keep) - set(spans)
        if unknown:
            raise ValueError(f'Unknown prefix segments: {sorted(unknown)}')
    return variants


def kept_positions(spans, keep):
    positions = []
    for name in keep:
        start, end = spans[name]
        positions.extend(range(start, end))
    return sorted(positions)


def condition_token_count(spans, keep):
    return sum(end - start for name, (start, end) in spans.items() if name in keep)


def deviation_stats(actual, reference):
    """rms/max/per-arm action divergence, matching diagnose_gate_injection.py."""
    import numpy as np
    d = np.asarray(actual, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    if d.shape[-1] != 14:
        raise ValueError('Expected 14-DoF dual-arm actions')
    return {'max_abs': float(np.abs(d).max()),
            'rms': float(np.sqrt((d ** 2).mean())),
            'arm_rms': [float(np.sqrt((d[:, :7] ** 2).mean())),
                        float(np.sqrt((d[:, 7:] ** 2).mean()))],
            'gripper_max_abs': float(np.abs(d[:, [6, 13]]).max())}


def load_bearing_verdict(rms, measured_jitter_rms):
    """Read the review's rule: below this run's own seed noise is not load-bearing.

    The band between 1x and 2x the measured jitter is reported as INDISTINCT
    rather than forced to a side.
    """
    if not measured_jitter_rms > 0:
        raise ValueError('Need a positive measured seed-jitter scale')
    ratio = rms / measured_jitter_rms
    if ratio < 1.0:
        verdict = 'NOT_LOAD_BEARING'
    elif ratio < 2.0:
        verdict = 'INDISTINCT'
    else:
        verdict = 'LOAD_BEARING'
    return {'rms_over_measured_jitter': ratio, 'verdict': verdict}
