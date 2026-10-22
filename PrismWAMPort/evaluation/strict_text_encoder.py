"""Load the released T5 tensors strictly without an FP32 initialization copy."""
from pathlib import Path
import torch


def load_text_encoder(root, device):
    from prismwam.models.wan22.wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer
    from prismwam.models.wan22.helpers.io import hash_model_file
    path = Path(root) / 'weights/Wan-AI/Wan2.2-TI2V-5B'
    checkpoint = path / 'models_t5_umt5-xxl-enc-bf16.pth'
    if hash_model_file(str(checkpoint)) != '9c8818c2cbea55eca56c7b447df170da':
        raise ValueError('T5 registry structure hash mismatch')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if not all(isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16 for v in state.values()):
        raise ValueError('Expected the original BF16 T5 tensors')
    with torch.device('meta'):
        model = WanTextEncoder()
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().requires_grad_(False).to(device)
    tokenizer = HuggingfaceTokenizer(name=str(path / 'google/umt5-xxl'), seq_len=128, clean='whitespace')
    receipt = {'strict': True, 'tensor_count': len(state), 'parameters': sum(p.numel() for p in model.parameters()),
               'dtype': 'bfloat16', 'initialization': 'meta, strict assign; original BF16 tensors unchanged'}
    return model, tokenizer, receipt
