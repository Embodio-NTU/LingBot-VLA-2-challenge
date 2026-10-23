"""Explicit, hash-bound review of a preserved infrastructure exception.

This permits one retry of the same seed; it never turns an exception into a
policy outcome or changes the seed plan. Missing or mismatched review fails closed.
"""
import hashlib,json

def attempt_sha256(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def reviewed(row, reviews):
    key=attempt_sha256(row);r=reviews.get(key,{})
    if (row.get('classification')=='runtime_error' and row.get('depth_source')=='simulator_ground_truth'
        and row.get('task')=='blocks_ranking_size' and row.get('seed')==1300000
        and row.get('actions_executed')==229 and row.get('original_failure_stage')=='observation_processing'
        and row.get('error')=="ValueError('Invalid aligned RoboTwin GT depth in millimetres')"):
        return bool(r.get('decision')=='confirmed_gt_depth_wrapper_preprocessing_error_retry_same_seed'
            and r.get('seed')==row['seed'] and r.get('task_episode')==row['task_episode']
            and r.get('evidence_sha256') and r.get('fixed_runner_sha256'))
    return bool(row.get('classification')=='runtime_error'
        and row.get('task')=='open_laptop' and row.get('actions_executed')==0
        and row.get('original_failure_stage')=='simulator_action'
        and row.get('error')=="AttributeError(\"'open_laptop' object has no attribute 'arm_tag'\")"
        and r.get('decision')=='confirmed_wrapper_initialization_error_retry_same_seed'
        and r.get('seed')==row.get('seed') and r.get('task_episode')==row.get('task_episode')
        and r.get('evidence_sha256') and r.get('fixed_runner_sha256'))
