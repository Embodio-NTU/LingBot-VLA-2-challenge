"""Library-free validation of the existing hash-pinned V3 schedule contract."""
import ast
import hashlib
import math

SOURCE_HASHES = {
    'adapter.py': '364751b29e3c65350ca42de9137ddd9a2e86e77d6b94d3555ffb560bfe02e2f0',
    's1_port.py': 'a49fa35b5e2840dbaa271129ae06628d4760cc0784a926ec7f9045ba70c8fce7',
    'prefix.py': 'e7f896a0114ca4377706d24db273b9e785ac8b28eb5d5bab7768ab45b5a3d257',
}


def require(ok, message):
    if not ok: raise ValueError(message)


def expected_inference(config, step, source):
    require(hashlib.sha256(source.encode('utf-8')).hexdigest() == SOURCE_HASHES['s1_port.py'], 'Foreign schedule source')
    # Extract only the two existing pure functions AFTER exact source allowlist
    # validation. No module imports, constructors, pickle or model code execute.
    names = {'scheduled_gain', 'anchor_action_scale'}
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in names]
    require({n.name for n in functions} == names and len(functions) == 2, 'Missing pinned schedule functions')
    namespace = {'math': math}
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<hash-pinned-v3-schedule>', 'exec'), namespace)
    require(config['topology'] == 'segment_residual_v3' and config['prefix_trainable'] is True and
            config['segment_rank'] == 8, 'Wrong v3 topology/segment/prefix contract')
    require(type(step) is int and step >= 0 and config['total_updates'] > 0, 'Invalid update')
    return dict(topology=config['topology'], schedule_update=step,
        gain=namespace['scheduled_gain'](step, config.get('gate_start_updates', 0), config.get('gate_ramp_updates', 1),
                                        config['gate_target'], initial=config.get('gate_initial', 0.)),
        gate_offset=config['gate_offset'], gain_semantics='checkpoint_boundary_next_update', segment_rank=config['segment_rank'],
        anchor_action_scale=namespace['anchor_action_scale'](min(step, config['total_updates'] - 1),
            config['anchor_hold_updates'], config['total_updates'], config['anchor_action'], config['anchor_action_final']))


def check_inference(saved, config, step, source):
    require(saved == expected_inference(config, step, source), 'Saved gain/segment/anchor schedule differs')
    require(math.isfinite(saved['gain']) and 0 <= saved['gain'] <= 1 and math.isfinite(saved['gate_offset']) and
            saved['gate_offset'] >= 0, 'Invalid gain state')
