"""Read-only validation of the other route's immutable shared publication."""
import argparse
import hashlib
import json
from pathlib import Path
from History.evaluation.statistics import C_TASKS

R004_SHA='e94062541d6253dacfa96d9181f1de406d198979f7c71b25777ba2af679a1468'
R001_SHA='016cb2f3a423cf1c533806af377b8e661bb916bfdb79d6f3e02dd82c5fc3f22f'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(shared,r004,r001,expected_episode_sha,rtc_fixtures=None,rtc_v1=None):
    shared=Path(shared).resolve();r004=Path(r004);r001=Path(r001)
    if sha(r004)!=R004_SHA or sha(r001)!=R001_SHA:raise ValueError('Original manifest hash mismatch')
    checks={}
    for line in (shared/'SHA256SUMS').read_text().splitlines():
        digest,relative=line.split(maxsplit=1);relative=relative.lstrip('*')
        path=(shared/relative).resolve()
        if not path.is_relative_to(shared):raise ValueError('Checksum path outside publication')
        if sha(path)!=digest:raise ValueError(f'Shared checksum mismatch: {relative}')
        checks[relative]=digest
    if not {'valid_seeds.json','provenance.json'}<=set(checks):raise ValueError('Missing manifest/provenance checksums')
    manifest=json.loads((shared/'valid_seeds.json').read_text())
    provenance=json.loads((shared/'provenance.json').read_text())
    if manifest['original_sha256']!=R004_SHA or provenance['base_sha256']!=R004_SHA:
        raise ValueError('Shared list changed its original source')
    immediate_base=Path(provenance['base'])
    immediate_sha=sha(immediate_base)
    if immediate_sha!=manifest.get('base_sha256',R004_SHA):
        raise ValueError('Shared immediate-parent manifest checksum mismatch')
    if provenance['episode_script_sha256']!=expected_episode_sha:
        raise ValueError('Expert-screen script differs from the inspected plan/check/instruction-fallback implementation')
    old=json.loads(r004.read_text())['seeds'];r1=json.loads(r001.read_text())['seeds'];seeds=manifest['seeds']
    fixtures=json.loads(Path(rtc_fixtures).read_text()) if rtc_fixtures else None
    rtc_manifest=json.loads(Path(rtc_v1).read_text()) if rtc_v1 else None
    if rtc_v1 and sha(rtc_v1)!='cd56ca2ec4038f21d632d539043143636fb5e776fb82194f786c0a485b2e6ae3':
        raise ValueError('RTC A frozen v1 checksum mismatch')
    report=dict(shared=str(shared),manifest_sha256=checks['valid_seeds.json'],
                revision=manifest['revision'],checksum_files=len(checks),tasks={},
                required_indices=list(range(10,30)),screening_script_sha256=provenance['screening_script_sha256'],
                episode_script_sha256=expected_episode_sha,accepted=True,
                immediate_base=str(immediate_base),immediate_base_sha256=immediate_sha,
                provenance_base_sha256_label='original r004, not immediate parent' if immediate_sha!=R004_SHA else 'original r004',
                rtc_fixtures=rtc_fixtures,rtc_fixture_schema='raw records retained for overlap review' if fixtures else None)
    if rtc_manifest:
        report['rtc_a_overlap']={}
        for setting in ['clean','randomized']:
            report['rtc_a_overlap'][setting]={}
            for task in ['click_bell','lift_pot','move_can_pot','click_alarmclock','place_can_basket','hanging_mug']:
                c=set(manifest['seeds'][setting][task][10:30]) if task in C_TASKS else set()
                a=set(rtc_manifest['seeds'][setting].get(task,[])[0:20])
                report['rtc_a_overlap'][setting][task]=dict(c_indices_10_29=sorted(c),rtc_a_indices_0_19=sorted(a),
                    overlap=sorted(c&a),overlap_count=len(c&a),rtc_a_manifest_sha256=sha(rtc_v1))
    for setting in ['clean','randomized']:
        report['tasks'][setting]={}
        for task in C_TASKS:
            raw=seeds[setting][task]
            if len(raw)<30:raise ValueError(f'C needs 30 total seeds, publication has {len(raw)}: {setting}/{task}')
            if len(raw)!=len(set(raw)):raise ValueError('Duplicate raw seeds')
            if raw[:len(old[setting][task])]!=old[setting][task]:raise ValueError('Published extension changed original D seeds')
            chosen=raw[10:30]
            legacy=r1.get(setting,{}).get(task)
            record=dict(c_seeds=chosen,d_overlap=sorted(set(chosen)&set(old[setting][task][:10])),
                        r001_10_29_overlap=sorted(set(chosen)&set(legacy[10:30])) if legacy is not None else None,
                        r001_10_29_equal=chosen==legacy[10:30] if legacy is not None else None,
                        r001_setting_available=legacy is not None,cases=[])
            if record['d_overlap']:raise ValueError('C and D task-seeds overlap')
            for seed in chosen:
                relative=f'cases/{setting}/{task}/{seed:03d}.json'
                data=json.loads((shared/relative).read_text());proof=provenance['cases'][f'{setting}/{task}/{seed}']
                if relative not in checks or checks[relative]!=proof['sha256']:raise ValueError('Case checksum/provenance mismatch')
                if data['status']!='valid' or data.get('error') or data['seed']!=seed:
                    raise ValueError('Nonvalid frozen shared case')
                if not (data.get('expert_plan_success') is True and data.get('expert_check_success') is True):
                    raise ValueError('New C cases must explicitly record plan_success AND check_success')
                if data.get('expert_success') is not True or not data.get('instruction'):raise ValueError('Missing expert success/instruction')
                scene=hashlib.sha256(json.dumps(data['initial_scene'],sort_keys=True).encode()).hexdigest()
                if scene!=proof['initial_scene_sha256']:raise ValueError('Initial scene provenance mismatch')
                record['cases'].append(dict(seed=seed,sha256=checks[relative],instruction=data['instruction'],
                                           screen_rule=data.get('screen_rule')))
            report['tasks'][setting][task]=record
    if fixtures is not None:report['rtc_fixture_records']=fixtures
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['shared','r004','r001','expected-episode-sha','output']:p.add_argument('--'+key,required=True)
    p.add_argument('--rtc-fixtures');p.add_argument('--rtc-v1');a=p.parse_args()
    report=audit(a.shared,a.r004,a.r001,a.expected_episode_sha,a.rtc_fixtures,a.rtc_v1)
    with Path(a.output).open('x') as f:json.dump(report,f,indent=2);f.write('\n')
    print('SHARED_C_SEEDS_VERIFIED',report['manifest_sha256'])
