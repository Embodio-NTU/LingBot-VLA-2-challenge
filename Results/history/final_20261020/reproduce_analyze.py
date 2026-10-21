import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from History.evaluation.report import analyze,dependency,write_report
from History.evaluation.statistics import C_TASKS,paired,select_k


def main(args):
    evidence_path=Path(args.evidence)
    evidence=json.loads(evidence_path.read_text())
    rows=evidence['rows']
    output=Path(args.output)
    output.mkdir(parents=True,exist_ok=False)
    assert len(rows)==4440 and all(row['status']=='valid' for row in rows)
    assert len({(row['group'],row['task'],row['setting'],row['seed']) for row in rows})==len(rows)
    phase_rows={phase:[row for row in rows if row['phase']==phase] for phase in ['C','D','dependency']}
    selection=select_k(phase_rows['C'],'history10k','control10k')
    diagnostic=dependency(phase_rows['C']+phase_rows['dependency'],'history10k','control10k',selection['k'])
    for phase,selected in [('C',phase_rows['C']),('D',phase_rows['D']),('dependency',phase_rows['dependency'])]:
        prefixes={'C':('C_',),'D':('D35_','d8k35_'),'dependency':('dependency_',)}[phase]
        sources=[source for source in evidence['sources'] if Path(source['root']).name.startswith(prefixes)]
        groups={row['group'] for row in selected}
        health={group:value for group,value in evidence['health'].items() if group in groups}
        decision=selection if phase=='C' else diagnostic if phase=='dependency' else None
        write_report(output/phase,selected,sources,health,decision)
    def subset(phase,model,setting,task=None,k=35,mode='normal'):
        return [row for row in rows if row['phase']==phase and row['model']==model and row['setting']==setting
                and row['k']==k and row['history_mode']==mode and (task is None or row['task']==task)]
    comparisons=[]
    tasks=sorted({row['task'] for row in phase_rows['D']})
    for phase,phase_tasks,ks in [('D',tasks,[35]),('C',list(C_TASKS),[20,35])]:
        for task in phase_tasks:
            for setting in ['clean','randomized']:
                for chunk in ks:
                    pairs=[('history10k','control10k')]
                    if phase=='D':pairs+=[('history10k','original8k'),('control10k','original8k')]
                    for left,right in pairs:
                        left_rows=subset(phase,left,setting,task,chunk)
                        right_rows=subset(phase,right,setting,task,chunk)
                        result=paired(left_rows,right_rows)
                        assert result['n']==(10 if phase=='D' else 20) and result['unpaired_a']==result['unpaired_b']==0
                        maps=[{row['seed']:row for row in selected} for selected in [left_rows,right_rows]]
                        seed_outcomes=[dict(seed=seed,a=maps[0][seed]['success'],b=maps[1][seed]['success'],
                                            a_steps=maps[0][seed]['episode_steps'],b_steps=maps[1][seed]['episode_steps'],
                                            a_dir=maps[0][seed]['job_dir'],b_dir=maps[1][seed]['job_dir'])
                                       for seed in sorted(maps[0])]
                        comparisons.append(dict(phase=phase,k=chunk,task=task,setting=setting,a=left,b=right,**result,seed_outcomes=seed_outcomes))
    focus_diagnostic=[]
    for task in C_TASKS:
        for setting in ['clean','randomized']:
            normal=subset('C','history10k',setting,task)
            control=subset('C','control10k',setting,task)
            for mode in ['off','shuffle']:
                altered=subset('dependency','history10k',setting,task,mode=mode)
                focus_diagnostic.append(dict(task=task,setting=setting,mode=mode,
                    versus_control=paired(altered,control),versus_history=paired(altered,normal)))
    all_comparisons=[]
    for setting in ['clean','randomized']:
        for exclude in [False,True]:
            for left,right in [('history10k','control10k'),('history10k','original8k'),('control10k','original8k')]:
                selected=[[row for row in subset('D',model,setting) if not exclude or row['task'] not in C_TASKS] for model in [left,right]]
                result=paired(*selected)
                assert result['n']==(440 if exclude else 500) and result['unpaired_a']==result['unpaired_b']==0
                all_comparisons.append(dict(a=left,b=right,setting=setting,exclude_c_tasks=exclude,**result))
    overlap={}
    for setting in ['clean','randomized']:
        c_keys={(row['task'],row['seed']) for row in subset('C','history10k',setting)}
        d_keys={(row['task'],row['seed']) for row in subset('D','history10k',setting)}
        overlap[setting]=sorted(c_keys&d_keys)
    findings=dict(collected_utc=evidence['collected_utc'],evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        selection=selection,dependency=diagnostic,global_comparisons=all_comparisons,task_comparisons=comparisons,
        task_dependency=focus_diagnostic,c_d_overlap=overlap,audits=evidence['audits'])
    with (output/'analysis.json').open('x') as stream:json.dump(findings,stream,indent=2)
    columns=['phase','k','task','setting','a','b','n','a_success','b_success','delta','delta_ci','wins','losses','mcnemar_exact_p']
    with (output/'per_task_comparisons.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(comparisons)
    with (output/'collection_integrity.json').open('x') as stream:json.dump({key:value for key,value in evidence.items() if key!='rows'},stream,indent=2)
    print('GLOBAL',json.dumps(all_comparisons))
    for task in C_TASKS:
        selected=[entry for entry in comparisons if entry['task']==task and entry['a']=='history10k' and entry['b']=='control10k']
        print('TASK',task,json.dumps([{key:value for key,value in entry.items() if key not in ['seed_outcomes','a_ci','b_ci','stratified_delta_ci','inference','bootstrap_unit']} for entry in selected]))
    print('DEPENDENCY',json.dumps(diagnostic))
    print('OVERLAP',overlap)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--evidence',required=True);parser.add_argument('--output',required=True)
    main(parser.parse_args())
