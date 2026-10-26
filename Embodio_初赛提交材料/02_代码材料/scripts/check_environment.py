"""Import/optional GPU checks; does not start a model or simulator episode."""
import argparse
import importlib
import importlib.metadata
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('kind', choices=('model', 'sim'))
p.add_argument('--gpu', action='store_true')
a = p.parse_args()
expected_python = (3, 12) if a.kind == 'model' else (3, 10)
if sys.version_info[:2] != expected_python:
    raise RuntimeError(f'Expected Python {expected_python}')
modules = (['torch', 'torchvision', 'flash_attn', 'lerobot.datasets.lerobot_dataset',
            'transformers', 'moge', 'mdm', 'utils3d', 'torchcodec', 'h5py', 'pyarrow', 'yaml']
           if a.kind == 'model' else
           ['torch', 'sapien', 'mplib', 'curobo', 'pytorch3d', 'warp', 'open3d',
            'cv2', 'yaml', 'websockets', 'msgpack', 'msgpack_numpy', 'XPolicyLab'])
for module in modules:
    importlib.import_module(module)
    print('IMPORT_OK', module)
import torch
if torch.__version__.split('+')[0] != '2.8.0' or torch.version.cuda != '12.8':
    raise RuntimeError('Expected PyTorch 2.8.0 with CUDA 12.8')
if a.gpu:
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if a.kind == 'model':
        from flash_attn import flash_attn_func
        q = torch.randn(1, 16, 4, 64, dtype=torch.bfloat16, device='cuda')
        assert torch.isfinite(flash_attn_func(q, q, q)).all()
    else:
        from pytorch3d.ops import knn_points
        from curobo.curobolib import geom, kinematics
        import warp
        warp.init()
        q = torch.randn(1, 8, 3, device='cuda')
        assert torch.isfinite(knn_points(q, q).dists).all()
    torch.cuda.synchronize()
    print('GPU_OPERATOR_CHECK_OK', torch.cuda.get_device_name(0))
print('Environment checks completed; full model loading and simulation are separate checks.')
