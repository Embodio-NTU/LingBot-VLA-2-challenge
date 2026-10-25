"""Canonical split resume state: frozen base once, adapter/moments/runtime apart.

The adapter file is sufficient only for model reconstruction with its frozen
base. Exact training continuation also requires optimizer, runtime and rank RNG.
No float subtraction, quantization or cumulative delta chain is used.
"""
from pathlib import Path
import torch
from s1_port import TOPOLOGY_V2, TOPOLOGY_V3, scheduled_gain, trainable_names

FORMAT = 'port_v2_split_resume_v1'
STATE_FILES = ('adapter.pt', 'optimizer.pt', 'runtime.pt')


def initialize_projection_masters(optim, projection):
    """Keep source FP32 precision; BF16 forward copies must not seed masters."""
    if optim.update or optim.microstep or optim.optimizer.state:
        raise ValueError('Projection initialization requires a fresh optimizer')
    if set(projection)!={'projection.weight','projection.bias'}:
        raise ValueError('Only projection weight and bias may migrate')
    with torch.no_grad():
        for name,value in projection.items():
            master=optim.master[name]
            if value.dtype!=torch.float32 or value.shape!=master.shape or not bool(torch.isfinite(value).all()):
                raise ValueError('Invalid warm-start master: '+name)
            master.copy_(value)
            optim.named[name].copy_(master)
        for name,master in optim.master.items():
            if name not in projection and (not name.endswith('.gate') or bool(master.any())):
                raise ValueError('Non-projection trainables must be fresh zero gates')


def inference_state(config, step):
    if config.get('topology') not in (TOPOLOGY_V2, TOPOLOGY_V3):
        raise ValueError('Split checkpoints require v2/v3 topology')
    result = {'topology': config['topology'], 'schedule_update': step,
            'gain': scheduled_gain(step, config.get('gate_start_updates', 0),
                                   config.get('gate_ramp_updates',1), config['gate_target'], initial=config.get('gate_initial',0.)),
            'gate_offset': config['gate_offset'],
            'gain_semantics': 'checkpoint_boundary_next_update'}
    if config['topology']==TOPOLOGY_V3:
        from s1_logic import S1Config
        c=S1Config(**config)
        result['anchor_action_scale']=c.anchor_action_for_update(min(step,c.total_updates-1))
        result['segment_rank']=config['segment_rank']
    return result


def initialize_regrafted_masters(optim, tensors):
    """Copy exact FP32 carried weights after master creation; never a BF16 round trip."""
    expected=trainable_names(TOPOLOGY_V2) if optim.config.topology==TOPOLOGY_V3 else {'projection.weight','projection.bias'}
    if optim.update or optim.microstep or optim.optimizer.state or set(tensors)!=expected:
        raise ValueError('Invalid fresh initialization or carried parameter set')
    with torch.no_grad():
        for name,value in tensors.items():
            master=optim.master[name]
            if value.dtype!=torch.float32 or value.shape!=master.shape or not bool(torch.isfinite(value).all()):
                raise ValueError('Invalid regrafted master: '+name)
            master.copy_(value);optim.named[name].copy_(master)


def validate_state(state, expected_step=None):
    optim = state['optim']; step = optim['update']; config = optim['config']
    if optim['microstep'] != 0 or state['sampler']['cursor'] != step * 1024:
        raise ValueError('Split checkpoint is not a complete global update')
    if expected_step is not None and step != expected_step:
        raise ValueError('Split checkpoint step mismatch')
    if state['augmentation'] != 'per-global-ordinal-v1':
        raise ValueError('Unknown global sample RNG semantics')
    master = optim['master']
    if set(master) != trainable_names(TOPOLOGY_V2):
        raise ValueError('Split adapter parameter inventory mismatch')
    for name, value in master.items():
        shape = (1280, 2560) if name == 'projection.weight' else (1280,) if name == 'projection.bias' else ()
        if tuple(value.shape) != shape or value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise ValueError('Invalid split adapter tensor: ' + name)
    expected = inference_state(config, step)
    if state.get('inference', expected) != expected:
        raise ValueError('Saved gain differs from checkpoint schedule')
    adam = optim['optimizer']
    ids = [i for group in adam.get('param_groups', []) for i in group['params']]
    if len(ids) != len(master) or len(set(ids)) != len(ids):
        raise ValueError('Optimizer parameter mapping mismatch')
    if set(adam['state']) != (set(ids) if step else set()):
        raise ValueError('Missing/foreign Adam state')
    for name, ident in zip(master, ids):
        if not step:
            continue
        item = adam['state'][ident]
        if set(item) != {'step', 'exp_avg', 'exp_avg_sq'} or float(item['step']) != step:
            raise ValueError('Adam step/fields mismatch: ' + name)
        for key in ('exp_avg', 'exp_avg_sq'):
            v = item[key]
            if v.shape != master[name].shape or v.dtype != torch.float32 or not bool(torch.isfinite(v).all()):
                raise ValueError('Invalid Adam moment: ' + name)
    return expected


def write_state(write, pending, state):
    inference = validate_state(state)
    optim = state['optim']
    write(pending, 'adapter.pt', {'format': 'port_v2_adapter_fp32_v1',
                                'master': optim['master'], 'inference': inference})
    write(pending, 'optimizer.pt', {'format': 'port_v2_adam_v1',
                                  'parameter_names': list(optim['master']),
                                  'optimizer': optim['optimizer']})
    write(pending, 'runtime.pt', {'format': FORMAT,
                                'optim_metadata': {k: v for k, v in optim.items()
                                                   if k not in ('master', 'optimizer')},
                                'sampler': state['sampler'],
                                'augmentation': state['augmentation'],
                                'inference': inference})


def read_state(path, manifest):
    """Call only after verifying the owning checkpoint's file hashes."""
    path = Path(path)
    if manifest['format'] != FORMAT:
        return torch.load(path / 'state.pt', map_location='cpu', weights_only=False)
    adapter = torch.load(path / 'adapter.pt', map_location='cpu', weights_only=True)
    optimizer = torch.load(path / 'optimizer.pt', map_location='cpu', weights_only=True)
    runtime = torch.load(path / 'runtime.pt', map_location='cpu', weights_only=False)
    if (adapter['format'], optimizer['format'], runtime['format']) != (
            'port_v2_adapter_fp32_v1', 'port_v2_adam_v1', FORMAT):
        raise ValueError('Split payload format mismatch')
    if optimizer['parameter_names'] != list(adapter['master']):
        raise ValueError('Named Adam mapping differs from adapter order')
    if adapter['inference'] != runtime['inference']:
        raise ValueError('Split inference state mismatch')
    state = {'optim': dict(runtime['optim_metadata'], master=adapter['master'],
                           optimizer=optimizer['optimizer']),
             'sampler': runtime['sampler'], 'augmentation': runtime['augmentation'],
             'inference': runtime['inference']}
    validate_state(state, manifest['step'])
    return state


def restore_initialization(provenance, base, *, resume):
    """Retain verified warm-start lineage without reapplying it on resume."""
    if not resume:
        return provenance
    previous = base['provenance']
    if 'init_from' in provenance:
        raise ValueError('Resume cannot reapply initialization')
    if 'init_from' in previous:
        provenance = dict(provenance, init_from=previous['init_from'])
    return provenance
