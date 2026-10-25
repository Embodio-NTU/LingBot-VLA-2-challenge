"""Production V3 loader for a single compact safetensors file and cached base.

The embedded runtime code must match the existing hard-pinned source hashes
before it can be imported. Metadata extraction never materializes model weights.
"""
from pathlib import Path

from single_compact_file import FORMAT, materialize_assets, single_metadata, verify


class SingleSegmentCheckpoint:
    def __init__(self, path, *, expected_run_id, expected_step, frozen_base_root):
        from safetensors import safe_open
        from segment_checkpoint import (BASE_HASH, compact_metadata, frozen_base,
                                        output_dtype, validate_provenance)
        from full_checkpoint import require
        self.path = Path(path).absolute()
        receipt = verify(self.path, run_id=expected_run_id, step=expected_step, base_digest=BASE_HASH)
        original, bundle, _, _ = single_metadata(self.path, run_id=expected_run_id, step=expected_step, base_digest=BASE_HASH)
        self._assets_owner, self.pack_root = materialize_assets(bundle)
        # Includes strict allowlisting of adapter.py/prefix.py/s1_port.py hashes.
        m = compact_metadata(self.pack_root, expected_run_id, expected_step, embedded=True)
        self.base = frozen_base(frozen_base_root)
        expected = validate_provenance(self.pack_root, m, self.base)
        self._reader = safe_open(self.path, framework='pt', device='cpu')
        require(set(self._reader.keys()) == set(expected), 'Incomplete V3 tensor inventory')
        for name, shape in expected.items():
            tensor = self._reader.get_tensor(name)
            require(list(tensor.shape) == list(shape) and tensor.dtype == output_dtype(name, m['storage_precision']),
                    'Wrong V3 tensor shape/dtype')
        self.root = self.base.root
        self.segment_manifest = original
        self.manifest = dict(original, format=FORMAT, files={'model.safetensors': dict(bytes=receipt['bytes'], sha256=receipt['sha256'])})
        self.single_file_receipt = receipt

    def names(self, *a, **kw): return self.base.names(*a, **kw)
    def state(self, *a, **kw): return self.base.state(*a, **kw)
    def tensor(self, name):
        from segment_checkpoint import output_dtype
        if name in self.segment_manifest['tensors']:
            # Storage remains FP32 by default. This matches the existing model's
            # master->forward dtype conversion, not an export-time quantization.
            return self._reader.get_tensor(name).to(output_dtype(name, 'forward'))
        return self.base.tensor(name)
