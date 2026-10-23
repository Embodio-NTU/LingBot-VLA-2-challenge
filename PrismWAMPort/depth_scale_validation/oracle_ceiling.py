"""Write a GT-oracle per-view calibration as an analysis ceiling. NEVER a training input.

Takes the per-view oracle scales a scorer run already measured and emits them in
the calibration schema so score_calibration.py can report the best attainable
single-scale-per-view metrics.
"""
import json, sys
score = json.load(open(sys.argv[1]))
out = {'ORACLE_GT_DERIVED': True, 'ground_truth_used': True,
       'note': 'analysis ceiling only; derived from simulator GT; never use for training',
       'per_camera': {},
       'per_view': {f"{r['episode']}/{r['frame']}/{r['camera']}": {'scale': r['raw']['oracle_scale']}
                    for r in score['views']}}
json.dump(out, open(sys.argv[2], 'w'), indent=1)
print('oracle views', len(out['per_view']))
