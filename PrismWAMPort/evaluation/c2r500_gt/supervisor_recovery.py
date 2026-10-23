"""Bounded retention for known task-object initialization errors only.

Pure decisions are CPU-testable. This module never starts/stops a process,
modifies episode records, retries a seed, or extends a diagnosis deadline.
"""
import hashlib,json

DIAGNOSIS_SECONDS = 300
KNOWN_FIELDS = {'open_laptop': {'arm_tag'}, 'place_object_scale': {'arm_tag'},
                'put_object_cabinet': {'arm_tag', 'origin_z'}}

def fingerprint(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def eligible_error(summary, pipeline):
    if summary.get('status') != 'BLOCKED' or pipeline.get('status') != 'BLOCKED':
        return None
    attempts=summary.get('attempts',[])
    if not attempts:
        return None
    row=attempts[-1]
    if (row.get('classification')=='runtime_error' and row.get('causal_review_required')
        and row.get('depth_source')=='simulator_ground_truth'
        and row.get('original_failure_stage')=='observation_processing'
        and row.get('error')=="ValueError('Invalid aligned RoboTwin GT depth in millimetres')"):
        return row
    if (row.get('classification')!='runtime_error' or not row.get('causal_review_required')
        or row.get('original_failure_stage')!='simulator_action' or row.get('actions_executed')!=0):
        return None
    # Zero completed calls can still mean a partly executed first action.
    # Eligibility is a known missing initialization field, not a zero-action claim.
    task=row.get('task')
    for field in KNOWN_FIELDS.get(task,set()):
        if row.get('error') == f'AttributeError("\'{task}\' object has no attribute \'{field}\'")':
            return row
    return None

def window(previous, summary, pipeline, endpoint_sha256, now):
    row=eligible_error(summary,pipeline)
    if row is None:
        return None
    key=fingerprint(row)
    if previous and previous.get('attempt_sha256')==key:
        if previous.get('endpoint_sha256')!=endpoint_sha256:
            raise ValueError('Do not reuse a diagnosis window for a different runtime')
        if previous['deadline_unix']-previous['started_unix']!=DIAGNOSIS_SECONDS:
            raise ValueError('Unexpected diagnosis interval')
        return previous
    return {'attempt_sha256':key,'endpoint_sha256':endpoint_sha256,
            'started_unix':now,'deadline_unix':now+DIAGNOSIS_SECONDS,
            'max_retention_seconds':DIAGNOSIS_SECONDS,'task':row['task'],'seed':row['seed']}

def resumed(original, current, pipeline, controller_count, runner_sha256):
    if current.get('status') not in ('RUNNING','COMPLETE'):
        return False
    if pipeline.get('status') not in ('EVALUATING_C2R500','SHARD_COMPLETE_PENDING_FINAL_VERIFICATION'):
        return False
    if controller_count != (1 if current['status']=='RUNNING' else 0):
        return False
    for key in ('checkpoint_step','adapter_sha256','selection_sha256','shard_id'):
        if current.get(key)!=original.get(key):
            return False
    old=original.get('attempts',[]);new=current.get('attempts',[])
    if new[:len(old)]!=old:
        return False  # No rewriting previous policy outcomes or the exception.
    row=old[-1];review=current.get('runtime_error_reviews',{}).get(fingerprint(row),{})
    return bool(review.get('decision') in ('confirmed_wrapper_initialization_error_retry_same_seed','confirmed_gt_depth_wrapper_preprocessing_error_retry_same_seed')
        and review.get('seed')==row['seed'] and review.get('task_episode')==row['task_episode']
        and review.get('evidence_sha256') and review.get('fixed_runner_sha256')==runner_sha256)

def decision(hold, now, resumed_verified, still_blocked_verified):
    if resumed_verified:
        return 'RESUME_MONITORING'
    if not still_blocked_verified:
        return 'STATE_UNCERTAIN_DO_NOT_RELEASE'
    return 'RELEASE_PRESERVED_BLOCKED_RUNTIME' if now>=hold['deadline_unix'] else 'BOUNDED_DIAGNOSIS'
