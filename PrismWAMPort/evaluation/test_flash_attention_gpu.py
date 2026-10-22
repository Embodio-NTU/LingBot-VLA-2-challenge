import json,time,torch
from pathlib import Path
from flash_attn import flash_attn_func
torch.manual_seed(15)
q,k,v=[torch.randn((1,286,40,128),device='cuda',dtype=torch.bfloat16) for _ in range(3)]
torch.cuda.synchronize();start=time.perf_counter()
y=flash_attn_func(q,k,v,dropout_p=0.,causal=False)
ref=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2).float(),k.transpose(1,2).float(),v.transpose(1,2).float()).transpose(1,2)
torch.cuda.synchronize()
err=(y.float()-ref).abs();assert torch.isfinite(y).all();assert torch.allclose(y.float(),ref,atol=.006,rtol=.04)
report={'status':'GPU_FLASH_ATTN_FORWARD_PASS','gpu':torch.cuda.get_device_name(),'dtype':str(q.dtype),'shape':list(q.shape),'max_abs_error':err.max().item(),'mean_abs_error':err.mean().item(),'elapsed_s':time.perf_counter()-start}
Path('/content/prism_eval_s15/flash_attention_gpu.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
