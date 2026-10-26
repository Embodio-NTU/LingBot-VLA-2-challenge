"""Read a self-describing single-file fusion export without dropping its trained prefix."""
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(data)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify_snapshot(root, source=None, committed=None):
    import torch
    from safetensors import safe_open
    root = Path(root)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from export_checkpoint import verify_export
    # Validate the tool branch's full embedded provenance and exact source bytes
    # before allocating tensors. The optional caller identity cannot be ignored.
    expected = committed or {}
    verify_export(root, expected.get('run_id'), expected.get('step'))
    completion = json.loads((root.parent / 'SINGLE_COMPLETE.json').read_text())
    require(root.name == completion['model'] and root.stat().st_size == completion['bytes'], 'Wrong single export')
    require(digest(root) == completion['sha256'], 'Single checkpoint SHA256 mismatch')
    with safe_open(root, framework='pt', device='cpu') as reader:
        require(reader.metadata()['format'] == 'lingbot_prism_single_segment_v1', 'Wrong single-file format')
        bundle = json.loads(reader.metadata()['bundle_json'])
        assets = bundle['assets']
        manifest = json.loads(assets['manifest.json'])
        require(hashlib.sha256(assets['manifest.json'].encode()).hexdigest() ==
                json.loads(assets['COMPLETE.json'])['manifest_sha256'], 'Embedded manifest mismatch')
        require(manifest['step'] == completion['step'] and manifest['run_id'] == completion['run_id'], 'Run/step mismatch')
        require(manifest['config']['topology'] == 'segment_residual_v3', 'Unsupported fusion topology')
        for name, item in manifest['files'].items():
            if name == 'model.safetensors':
                continue  # Its original tensor payload is checked individually below.
            content = assets[name].encode()
            require(len(content) == item['bytes'] and hashlib.sha256(content).hexdigest() == item['sha256'], name)
            if name.startswith('code/') and source is not None:
                require(digest(Path(source) / Path(name).name) == item['sha256'], 'Runtime source mismatch: ' + name)
        require(set(reader.keys()) == set(manifest['tensors']), 'Missing/extra trained tensor')
        tensors = {}
        for name in reader.keys():
            value = reader.get_tensor(name)
            spec = manifest['tensors'][name]
            require(list(value.shape) == spec['shape'] and str(value.dtype) == 'torch.float32', 'Tensor schema: ' + name)
            require(hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest() == spec['sha256'], 'Tensor hash: ' + name)
            require(bool(torch.isfinite(value).all()), 'Nonfinite tensor: ' + name)
            tensors[name] = value
    payload = dict(config=manifest['config'], topology='segment_residual_v3',
                   gate_offset=manifest['inference']['gate_offset'], gain=manifest['inference']['gain'],
                   segment_layout=manifest['segment_layout'],
                   adapter={k: v for k, v in tensors.items() if not k.startswith('prefix.')},
                   prefix={k[7:]: v for k, v in tensors.items() if k.startswith('prefix.')})
    require(len(payload['prefix']) == 721 and len(payload['adapter']) == 46, 'Unexpected v3 tensor inventory')
    receipt = dict(step=manifest['step'], run_id=manifest['run_id'], topology=payload['topology'],
                   checkpoint_sha256=completion['sha256'], tensors=len(tensors),
                   prefix_tensor_count=len(payload['prefix']), adapter_tensor_count=len(payload['adapter']),
                   source_checkpoint_manifest_sha256=manifest['source_checkpoint_manifest_sha256'],
                   storage_precision=manifest['storage_precision'], forward_precision=manifest['forward_precision'])
    return payload, receipt


def load_into_prefix(module, payload):
    import torch
    expected = module.trainable_named()
    state = payload['prefix']
    require(expected.keys() == state.keys(), 'Live trained prefix keys differ')
    with torch.no_grad():
        for name, param in expected.items():
            require(not param.is_meta and param.shape == state[name].shape, 'Prefix shape/meta mismatch: ' + name)
            param.copy_(state[name])
    return dict(strict_prefix_load=True, tensors_loaded=len(expected))


def load_into_adapter(adapter, payload):
    import torch
    from s1_optim import checked_trainables
    expected = checked_trainables(adapter)
    state = payload['adapter']
    require(expected.keys() == state.keys(), 'Live adapter keys differ')
    require(adapter.topology == payload['topology'] and adapter.gate_offset == payload['gate_offset'], 'Adapter topology mismatch')
    require(json.loads(json.dumps(adapter.segment_layout)) == payload['segment_layout'], 'Prefix segment layout mismatch')
    with torch.no_grad():
        for name, param in expected.items():
            require(not param.is_meta and param.shape == state[name].shape, 'Adapter shape mismatch: ' + name)
            param.copy_(state[name])
            require(torch.equal(param.cpu(), state[name].to(param.dtype)), 'Adapter copy mismatch: ' + name)
    gain = adapter.set_gain(payload['gain'])
    return dict(strict_adapter_load=True, tensors_loaded=len(expected), topology=adapter.topology, gain=gain)
