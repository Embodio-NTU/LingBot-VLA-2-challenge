"""Deterministic candidate ranking under the registered clean gate."""
from RTC.report import label
from RTC.statistics import clean_gate, paired_summary


def choose(rows, candidates, *, reference_k=37, allow_risk=False):
    """All candidates share a checkpoint. Returned evidence is reviewable JSON.

    Rank randomized point gains. When the candidate-vs-current difference is
    not significant, use clean gain, boundary continuity, then inference time.
    This is a selection rule on exploratory data, never a noninferiority claim.
    """
    indexed={}
    for row in rows:indexed.setdefault((row['group'],row['setting']),[]).append(row)
    references=set()
    evidence=[]
    for cfg in candidates:
        name=label(cfg)
        rk=(35 if cfg['k']==10 else cfg['k']) if reference_k is None else reference_k
        reference=f'original_k{rk}';references.add(reference)
        if not all((name,s) in indexed and (reference,s) in indexed for s in ('clean','randomized')):
            raise ValueError(f'Candidate/reference missing: {name}/{reference}')
        comparisons={s:paired_summary(indexed[(name,s)],indexed[(reference,s)]) for s in ('clean','randomized')}
        if any(not x['pairs'] for x in comparisons.values()):
            raise ValueError('Selection has no valid paired episodes')
        own=indexed[(name,'randomized')]
        def average(metric):
            values=[r[metric] for r in own if r.get(metric) is not None]
            return sum(values)/len(values) if values else float('inf')
        evidence.append(dict(config=cfg,group=name,comparisons=comparisons,
            clean_pass=clean_gate(comparisons['clean']),
            boundary=average('boundary_mean'),inference_time=average('inference_mean_s')))
    eligible=[x for x in evidence if x['clean_pass']]
    risk=not eligible
    if risk:
        if not allow_risk:return dict(selected=None,reason='NO_CLEAN_PASS',evidence=evidence)
        eligible=evidence
    eligible.sort(key=lambda e:(-e['comparisons']['randomized']['estimate'],e['group']))
    best=eligible[0]
    for other in eligible[1:]:
        delta=paired_summary(indexed[(other['group'],'randomized')],indexed[(best['group'],'randomized')])
        significant=delta['ci95'][0]>0 or delta['ci95'][1]<0
        if significant:
            if delta['estimate']>0:best=other
        else:
            def tie(x):return (x['comparisons']['clean']['estimate'],-x['boundary'],-x['inference_time'])
            if tie(other)>tie(best):best=other
    return dict(selected=best['config'],selected_group=best['group'],risk=risk,
        references=sorted(references),reason='EXPLORATORY_CLEAN_GATE_THEN_RANDOMIZED_AND_TIEBREAK',evidence=evidence)
