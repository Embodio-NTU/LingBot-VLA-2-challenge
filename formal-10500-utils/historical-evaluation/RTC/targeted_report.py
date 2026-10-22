"""Report the user-requested RTC k35 comparison against frozen A baselines."""
import argparse
import hashlib
import json
from pathlib import Path

from RTC.collect import validate_plan
from RTC.report import summarize
from RTC.statistics import paired_summary, success_summary


TASKS = ('click_bell', 'click_alarmclock', 'hanging_mug', 'lift_pot',
         'move_can_pot', 'place_can_basket')


def build(campaign, exports, output):
    root = Path(campaign)
    plan = json.loads((root/'jobs.json').read_text())
    rtc, missing = validate_plan(plan, list(map(Path, exports)))
    if missing or len(rtc) != 240:
        raise ValueError('Complete frozen 240-episode plan required')
    baseline = json.loads((root/'baselines.json').read_text())['rows']
    if len(baseline) != 480:
        raise ValueError('Expected two frozen k35 reference conditions')
    for row in rtc:
        for condition in ('original', 'combined'):
            ref = [r for r in baseline if (r['task'], r['setting'], r['seed'], r['condition']) ==
                   (row['task'], row['setting'], row['seed'], condition)]
            if len(ref) != 1:
                raise ValueError('Missing or duplicated reference episode')
            fields = ['checkpoint', 'k', 'episode_index', 'case_sha256', 'seed_manifest_sha256']
            if row['status'] == 'valid':
                fields += ['precision', 'vision_attention', 'norm_sha256', 'checkpoint_proofs_sha256']
            for field in fields:
                if row[field] != ref[0][field]:
                    raise ValueError(f'Incomparable {field}: {row["source_result"]}')
    output = Path(output)
    summarize([root/'baselines.json', *map(Path, exports)], output)
    comparisons = {}
    lines = ['# RTC k35：与原表相同设置的六任务成功率', '',
        '8k / k35 / BF16 / vision FA2 / H50 / flow10。RTC β10、α1、d0；'
        '每任务 clean/randomized 各20个共享v1 seed，与阶段A原始/组合基线逐seed、场景hash配对。', '',
        'RTC为本次240个新回合；两种参考复用原表k35的480行。此前人工展示回合不混入。'
        '跨动作专家内核差异已知：本表比较实际部署配置，不能将差值全归于引导。'
        '不进行代理视觉判定、不自动进入下一阶段。', '',
        '| task | setting | 原始 | 组合基线 | RTC | RTC−原始 pp | RTC−组合 pp |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    def rate(s):
        n = s['counts']['valid']
        return f'{s["successes"]}/{n} ({100*s["estimate"]:.1f}%)' if n else 'NA'
    def delta(p):
        return f'{100*p["estimate"]:+.1f}' if p['estimate'] is not None else 'NA'
    rows = baseline+rtc
    for task in TASKS:
        for setting in ('clean', 'randomized'):
            groups = {condition:[r for r in rows if r['task'] == task and
                      r['setting'] == setting and r['condition'] == condition]
                      for condition in ('original', 'combined', 'rtc')}
            if any(len(g) != 20 for g in groups.values()):
                raise ValueError('Cell coverage differs from original table')
            rates = {c:success_summary(g) for c,g in groups.items()}
            paired = {c:paired_summary(groups['rtc'], groups[c]) for c in ('original', 'combined')}
            comparisons[task+'/'+setting] = dict(success=rates, paired=paired)
            lines.append(f'| {task} | {setting} | {rate(rates["original"])} | '
                f'{rate(rates["combined"])} | {rate(rates["rtc"])} | '
                f'{delta(paired["original"])} | {delta(paired["combined"])} |')
    lines += ['', '## 配对差值与检验', '',
        '| task / setting | 参考 | 差值 pp [95% CI] | gained / lost | exact McNemar p |',
        '| --- | --- | --- | --- | ---: |']
    for key, record in comparisons.items():
        for ref,p in record['paired'].items():
            ci = 'NA' if p['ci95'] is None else ', '.join(f'{100*x:.1f}' for x in p['ci95'])
            probability = 'NA' if p['mcnemar_p'] is None else f'{p["mcnemar_p"]:.6g}'
            lines.append(f'| {key} | {ref} | {delta(p)} [{ci}] | '
                f'{p["gained"]} / {p["lost"]} | {probability} |')
    lines += ['', 'bootstrap1000、RNG20261017，配对seed；整体任务等权、clean/randomized分开。'
        '逐任务检验为探索性，未校正多重比较。valid用于成功率分母；invalid_env/runtime_error及缺失配对单列于report.json。'
        '未检出退化不等于非劣性证明。分类和视觉结论由用户决定。']
    (output/'task_comparison.json').write_text(json.dumps(comparisons, indent=2))
    (output/'task_comparison.md').write_text('\n'.join(lines)+'\n')
    for name in ('jobs.json', 'scope.json'):
        (output/name).write_bytes((root/name).read_bytes())
    (output/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+
        '  '+p.name+'\n' for p in sorted(output.iterdir()) if p.is_file() and p.name != 'SHA256SUMS'))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', required=True)
    parser.add_argument('--exports', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    print(build(args.campaign, args.exports, args.output))
