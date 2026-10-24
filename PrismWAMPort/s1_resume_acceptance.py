"""Nonempty-Adam real-model partial replay at a committed sanity-run boundary."""
from dataclasses import replace
import hashlib
import torch
from s1_elastic import load_distributed, partition_update
from s1_microbatch import encode_microbatch


def tensor_digest(values):
    digest=hashlib.sha256()
    for name,value in sorted(values.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def verify_resume(runtime, dataset, optim, sampler, store, config, rank, world, load_batch):
    if optim.update < 5 or not optim.optimizer.state:
        raise ValueError('Resume acceptance needs nonempty Adam at update >= 5')
    def optimizer_digest():
        tensors=dict(optim.master)
        for i,state in enumerate(optim.optimizer.state.values()):
            for key,value in state.items():
                if isinstance(value,torch.Tensor):tensors[f'adam/{i}/{key}']=value
        return tensor_digest(tensors)
    initial=optimizer_digest()
    def probe():
        positions=sampler.next_update()
        micro=next(iter(partition_update(positions,rank,world,config.microbatch)))
        samples,gens,decisions=load_batch(dataset,micro,config,optim.update)
        encoded=encode_microbatch(runtime,samples,gens,decisions,replace(config,microbatch=len(micro)))
        loss,parts=runtime.loss(encoded)
        optim.backward_samples(loss,len(micro))
        return dict(positions=micro,loss=float(loss),parts=[float(x) for x in parts],
                    gradients=tensor_digest({n:p.grad for n,p in optim.master.items()}),
                    targets=tensor_digest({str(i):t for i,t in enumerate(encoded[3])}))
    first=probe()
    load_distributed(store,optim,sampler)
    assert optimizer_digest()==initial
    second=probe()
    assert first==second,'Same-world real-model resume replay differs'
    load_distributed(store,optim,sampler)
    assert optimizer_digest()==initial
    return dict(status='PASS_NONEMPTY_ADAM_REAL_MODEL_RESUME',step=optim.update,world=world,rank=rank,
                optimizer_master_moments_exact=True,partial_gradient_target_loss_replay_exact=True,
                sampler_cursor=sampler.cursor,trace=first)
