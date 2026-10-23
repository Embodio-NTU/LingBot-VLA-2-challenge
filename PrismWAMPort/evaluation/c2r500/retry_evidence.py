"""Read-only categories; never change existing classifications or denominators."""
CATEGORIES = ('unstable_scene', 'expert_rejection', 'second_reset', 'runtime_exception', 'other_rejection')

def retry_category(a):
    if a.get('classification') == 'valid':
        return None
    if a.get('classification') == 'runtime_error':
        return 'runtime_exception'
    if a.get('classification') != 'simulator_rejection':
        return None
    attempts = a.get('expert_attempts', [])
    error = a.get('error', '')
    if (a.get('actions_executed', 0) == 0 and a.get('failure_stage') == 'simulator_setup'
            and any(e.get('success') is True for e in attempts) and 'UnStableError' in error):
        return 'second_reset'
    if a.get('actions_executed', 0) == 0 and any('Objects is unstable' in e.get('error', '') for e in attempts):
        return 'unstable_scene'
    if a.get('actions_executed', 0) == 0 and 'Bounded expert precheck found no feasible episode' in error:
        return 'expert_rejection'
    return 'other_rejection'

def needs_causal_review(a):
    if a.get('classification') == 'valid':
        return False
    return bool(a.get('causal_review_required') or a.get('actions_executed', 0) > 0
                or a.get('failure_stage') in {'simulator_action', 'simulator_observation', 'causal_review'})
