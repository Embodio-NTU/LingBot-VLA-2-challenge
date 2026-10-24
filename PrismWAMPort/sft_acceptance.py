"""Real-model replay and immutable-reference checks for the new SFT format."""
import hashlib
from dataclasses import replace
import torch
from s1_elastic import partition_update
from sft_checkpoint import load_distributed
from s1_logic import generator


@torch.no_grad()
def fixed_reference_receipt(runtime,dataset,config):
    gen=generator(config.seed,'sft_immutable_reference',0)
    sample=dataset.get(0,gen,False,False)
    decisions={k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
    encoded=runtime.encode(sample,gen,decisions,config)
    outputs=runtime.reference_predictions(encoded)
    return {'identity':sample['identity'],'outputs_sha256':tensor_digest({str(i):v for i,v in enumerate(outputs)})}


def tensor_digest(values):
    digest=hashlib.sha256()
    for name,value in sorted(values.items()):
        digest.update(repr((name,tuple(value.shape),str(value.dtype))).encode())
        for chunk in value.detach().reshape(-1).split(4*1024*1024):
            digest.update(chunk.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def verify_resume(runtime,dataset,optim,sampler,store,config,rank,world,load_batch):
    if optim.update<505 or not optim.optimizer.state:raise ValueError('Need five real SFT updates')
    def optimizer_digest():
        tensors=dict(optim.master)
        for name,p in optim.master.items():
            for key,value in optim.optimizer.state[p].items():
                if isinstance(value,torch.Tensor):tensors[f'adam/{name}/{key}']=value
        return tensor_digest(tensors)
    initial=optimizer_digest()
    def probe():
        positions=sampler.next_update()
        micro=next(iter(partition_update(positions,rank,world,config.microbatch)))
        samples,gens,decisions=load_batch(dataset,micro,config,optim.update)
        encoded=runtime.encode_sft(samples,gens,decisions,replace(config,microbatch=len(micro)))
        reference=runtime.reference_predictions(encoded)
        loss,parts=runtime.loss(encoded)
        optim.backward_samples(loss,len(micro))
        assert all(runtime.gradient_paths.values()),runtime.gradient_paths
        assert all(p.grad is None for p in runtime.reference.parameters())
        return dict(positions=micro,loss=float(loss),parts=[float(x) for x in parts],
                    gradients=tensor_digest(optim.gradients),
                    targets=tensor_digest({str(i):t for i,t in enumerate(encoded[0][3])}),
                    reference=tensor_digest({str(i):t for i,t in enumerate(reference)}))
    first=probe()
    load_distributed(store,optim,sampler)
    assert optimizer_digest()==initial
    second=probe()
    assert first==second,'Real SFT resume replay differs'
    load_distributed(store,optim,sampler)
    assert optimizer_digest()==initial
    return dict(status='PASS_NONEMPTY_ADAM_SFT_RESUME',step=optim.update,world=world,rank=rank,
                optimizer_master_moments_exact=True,partial_gradient_target_loss_reference_replay_exact=True,
                sampler_cursor=sampler.cursor,trace=first)
