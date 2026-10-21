import csv
import json
from pathlib import Path
from History.evaluation.report import dependency
from History.evaluation.statistics import C_TASKS,paired,select_k


root=Path(__file__).resolve().parent
rows=[]
integers={'seed','episode_index','k','success','H','flow_steps','policy_seed','history_inferences','total_inferences','num_inference_calls','episode_steps'}
for phase in ['C','D','dependency']:
    with (root/phase/'episodes.csv').open() as stream:
        for record in csv.DictReader(stream):
            rows.append({key:int(value) if key in integers else value for key,value in record.items()})
expected=json.loads((root/'analysis.json').read_text())
assert len(rows)==4440
assert len({(row['group'],row['task'],row['setting'],row['seed']) for row in rows})==4440
assert all(row['status']=='valid' for row in rows)
selection=select_k([row for row in rows if row['phase']=='C'],'history10k','control10k')
assert json.loads(json.dumps(selection))==expected['selection']
assert dependency([row for row in rows if row['phase'] in ['C','dependency']],'history10k','control10k',35)==expected['dependency']
for comparison in expected['global_comparisons']+expected['task_comparisons']:
    def subset(model):
        return [row for row in rows if row['phase']==comparison.get('phase','D') and row['model']==model
                and row['setting']==comparison['setting'] and row['k']==comparison.get('k',35) and row['history_mode']=='normal'
                and ('task' not in comparison or row['task']==comparison['task'])
                and (not comparison.get('exclude_c_tasks') or row['task'] not in C_TASKS)]
    observed=paired(subset(comparison['a']),subset(comparison['b']))
    for key,value in observed.items():
        assert value==comparison[key],(comparison.get('task'),comparison['setting'],key)
for comparison in expected['task_dependency']:
    altered=[row for row in rows if row['phase']=='dependency' and row['task']==comparison['task']
             and row['setting']==comparison['setting'] and row['history_mode']==comparison['mode']]
    for model,label in [('history10k','versus_history'),('control10k','versus_control')]:
        reference=[row for row in rows if row['phase']=='C' and row['model']==model and row['k']==35
                   and row['task']==comparison['task'] and row['setting']==comparison['setting']]
        assert paired(altered,reference)==comparison[label],(comparison['task'],comparison['mode'],label)
for setting in ['clean','randomized']:
    c_keys={(row['task'],row['seed']) for row in rows if row['phase']=='C' and row['setting']==setting}
    d_keys={(row['task'],row['seed']) for row in rows if row['phase']=='D' and row['setting']==setting}
    assert not c_keys&d_keys
print('Verified 4440 CSV rows, C selection, all dependency/global/task comparisons and C/D seed separation.')
