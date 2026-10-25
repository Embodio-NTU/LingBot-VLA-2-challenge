"""Adapter-only S1 trainer and bounded four-GPU acceptance pilot.

Default pilot performs update0, saves, runs update1, restores, repeats update1.
A long run requires explicit --mode train and calibrated or explicitly approved raw data.
"""
import argparse,hashlib,json,os,time
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.distributed as dist
from s1_logic import S1Config,SampleStream,generator,sha256,capture_rng,restore_rng
from s1_port import TOPOLOGY_V1,TOPOLOGY_V3
from s1_optim import MasterOptimizer,checked_trainables,frozen_digest,save_checkpoint,load_checkpoint
from s1_data import CleanWindows
from s1_runtime import S1Runtime
from adapter import predict_noise
from s1_monitor import evaluate,validation_indices
from s1_microbatch import iter_microbatches,encode_microbatch


def digest(values):
    h=hashlib.sha256()
    def add(value):
        if isinstance(value,torch.Tensor):h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value,dict):
            for key in sorted(value,key=str):h.update(str(key).encode());add(value[key])
        elif isinstance(value,(list,tuple)):
            for x in value:add(x)
        else:h.update(repr(value).encode())
    add(values);return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--prefix-export',required=True);p.add_argument('--out',required=True)
    p.add_argument('--config');p.add_argument('--resume');p.add_argument('--mode',choices=('pilot','train'),default='pilot')
    p.add_argument('--updates',type=int,default=3)
    p.add_argument('--validate-every',type=int,default=100);a=p.parse_args()
    rank=int(os.environ.get('LOCAL_RANK','0'));world=int(os.environ.get('WORLD_SIZE','1'))
    root=Path(a.root);os.environ['PRISMWAM_WEIGHTS_ROOT']=str(root/'weights')
    torch.cuda.set_device(rank)
    if world>1:dist.init_process_group('nccl')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    config=S1Config(**json.loads(Path(a.config).read_text())) if a.config else S1Config()
    if not 1<=a.updates<=config.total_updates or a.validate_every<1:raise ValueError('Invalid stopping update/validation cadence')
    if world!=4 or config.microbatch not in (1,4,8) or world*config.microbatch*config.accumulation not in (64,1024):
        raise ValueError('Require four ranks, validated microbatch1/4/8, and explicit global64 or1024')
    if a.mode=='pilot' and a.updates!=3:raise ValueError('Pilot has exactly three diagnostic updates including replay')
    # This harness is the four-A100 pilot. Adding the prefix to the optimizer costs
    # FP32 masters, their gradients and two Adam moments over 4.47e9 parameters --
    # about 152GiB per rank on top of the 71.4GiB microbatch-1 peak, which no 80GiB
    # card can hold. The residual half of segment_residual_v3 (prefix_trainable
    # false) runs here exactly as v2 does; the unfreeze belongs to the elastic
    # worker on 288GiB parts.
    if config.prefix_trainable:raise ValueError('Finetuning the LingBot prefix requires s1_elastic_train.py on >=288GiB devices')
    torch.manual_seed(config.seed)
    out=Path(a.out)
    if rank==0:out.mkdir(exist_ok=False,parents=True)
    if dist.is_initialized():dist.barrier()
    train=CleanWindows(a.manifest,'train',str(root/'reference/robotwin'),allow_uncalibrated=a.mode=='pilot')
    val=CleanWindows(a.manifest,'val',str(root/'reference/robotwin'),allow_uncalibrated=a.mode=='pilot')
    runtime=S1Runtime(root,Path(a.prefix_export),f'cuda:{rank}',config=config)
    named=checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
    optim=MasterOptimizer(named,config);stream=SampleStream(len(train),config.seed,rank,world)
    provenance={'data_manifest':sha256(a.manifest),'config':config.as_dict(),
                'photo_config':sha256(Path(__file__).with_name('s1_photometric.json')),
                'source':{f.name:sha256(f) for f in [*Path(__file__).parent.glob('s1_*.py'),
                    Path(__file__).with_name('adapter.py'),Path(__file__).with_name('prefix.py'),
                    Path(__file__).with_name('prefix_patch.py')]},
                'augmentation_source':sha256(Path(__file__).parent.parent/'Augmentation/V6/augment.py'),
                'star_stats':sha256(root/'weights/THUSI-Lab/PrismWAM-Star/robotwin/action_stats.pt'),
                'prefix_manifest':sha256(Path(a.prefix_export)/'manifest.json')}
    report={'status':'RUNNING','rank':rank,'world':world,'microbatch':config.microbatch,'accumulation':config.accumulation,
            'global_batch':world*config.microbatch*config.accumulation,'mode':a.mode,'train_windows':len(train),'val_windows':len(val),
            'train_episodes':len(train.records),'val_episodes':len(val.records),'trainable_tensors':len(named),
            'trainable_parameters':sum(p.numel() for p in named.values()),'precision':'BF16 forward; FP32 masters/accumulation/Adam moments',
            'calibration':'raw diagnostic override' if a.mode=='pilot' else ('explicit versioned raw recipe '+train.approved_raw_recipe if train.approved_raw_recipe else 'accepted calibrated sidecars'),
            'config':config.as_dict(),'updates':[]}
    report['parameter_inventory']={
        'model_unique_parameters':sum(p.numel() for p in runtime.model.parameters()),
        'prefix_unique_parameters':sum(p.numel() for p in runtime.prefix.parameters()),
        'children_shared_counts_not_additive':{name:{'parameters':sum(p.numel() for p in module.parameters()),
            'trainable':sum(p.numel() for p in module.parameters() if p.requires_grad),
            'training':module.training} for name,module in runtime.model.named_children()},
        'video_blocks':len(runtime.model.video_expert.blocks),
        'mixed_attention_checkpointing':runtime.model.mot.mot_checkpoint_mixed_attn,
        'video_post_block_checkpointing':getattr(runtime.model.video_expert,'use_gradient_checkpointing',False),
        'action_post_block_checkpointing':getattr(runtime.model.action_expert,'use_gradient_checkpointing',False),
        'mot_training':runtime.model.mot.training,
        'active_nonzero_dropout_modules':[name for name,module in runtime.model.named_modules()
            if isinstance(module,torch.nn.Dropout) and module.training and module.p>0]}
    def save():
        pending=out/f'rank{rank}.json.tmp';pending.write_text(json.dumps(report,indent=2));os.replace(pending,out/f'rank{rank}.json')
    def stamp():torch.cuda.synchronize();return time.perf_counter()
    save()
    if rank==0:
        report['frozen_before']=frozen_digest(runtime.model,runtime.prefix);save()
    frozen=[report.get('frozen_before')]
    if dist.is_initialized():dist.broadcast_object_list(frozen,src=0);dist.barrier()
    provenance['frozen_loaded_weights_sha256']=frozen[0]
    report['provenance']=provenance
    report['full_S1_started']=a.mode=='train'
    # Actual causal temporal-VAE test: arbitrary future padding cannot alter
    # earlier valid latents. All three Star positions remain targets when real.
    with torch.no_grad():
        sample=train.get(0,generator(1),False,False)
        video=sample['depth'][None].cuda().bfloat16()
        original=runtime.model._encode_video_latents(video)
        changed=video.clone();changed[:,:,5:]=torch.randn_like(changed[:,:,5:])
        modified=runtime.model._encode_video_latents(changed)
        if isinstance(original,list):original=torch.stack(original);modified=torch.stack(modified)
        report['vae_causality']={'latent_shape':list(original.shape),'future5plus_preserves_first_two_exact':torch.equal(original[:,:,:2],modified[:,:,:2]),
                                 'future_change_affects_last':not torch.equal(original[:,:,2:],modified[:,:,2:])}
        assert report['vae_causality']['future5plus_preserves_first_two_exact'] and report['vae_causality']['future_change_affects_last']
        changed=video.clone();changed[:,:,1:]=torch.randn_like(changed[:,:,1:])
        modified=runtime.model._encode_video_latents(changed)
        if isinstance(modified,list):modified=torch.stack(modified)
        report['vae_causality']['future1plus_preserves_first_exact']=torch.equal(original[:,:,:1],modified[:,:,:1])
        assert report['vae_causality']['future1plus_preserves_first_exact']
        # Affected regression: explicit stochastic inputs, zero gates, all
        # dropout disabled must still match the released differentiable core.
        decisions={k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
        encoded=runtime.encode(sample,generator(7),decisions,config)
        args=encoded[2];expected_args={k:v for k,v in args.items() if k not in ('depth_context_mask','depth_clip_keep','drop_depth_rgb_edge')}
        expected=runtime.model._predict_depth_action_noise(**expected_args)
        actual=predict_noise(runtime.model,**args,vlm_payload=runtime.adapter.payload(encoded[0],encoded[1]))
        report['zero_gate_stochastic_noise_exact']=[torch.equal(x,y) for x,y in zip(expected,actual)]
        assert all(report['zero_gate_stochastic_noise_exact'])
        del encoded,args,expected_args,expected,actual,video,changed,modified,original
    save()
    if a.resume:load_checkpoint(a.resume,optim,stream,provenance)
    if a.mode=='train' and optim.update>=a.updates:raise ValueError('Stopping update must be beyond the restored update')
    def update(label):
        if dist.is_initialized():dist.barrier()
        # Deterministic forced replacement fraction for this update; a no-op for
        # the v1 LoRA-residual topology, whose gain is pinned at zero.
        gain=runtime.adapter.set_gain(config.gain_for_update(min(optim.update,config.total_updates-1)))
        torch.cuda.reset_peak_memory_stats();start=stamp();totals={k:0. for k in ('io_augmentation','encoders_prefill','forward','backward')};trace=[];losses=[];decisions_count={k:0 for k in ('photo','style','clip','text','edge')}
        batches=iter_microbatches(train,stream,config,optim.update,config.accumulation)
        for _ in range(config.accumulation):
            begin=stamp()
            samples,gens,decisions,positions=next(batches);loaded=stamp()
            encoded=encode_microbatch(runtime,samples,gens,decisions,config);encoded_at=stamp()
            if 'frozen_encoding_detached' not in report:
                def detached(value):
                    if isinstance(value,torch.Tensor):return not value.requires_grad
                    if isinstance(value,dict):return all(detached(v) for v in value.values())
                    if isinstance(value,(tuple,list)):return all(detached(v) for v in value)
                    return True
                report['frozen_encoding_detached']=detached(encoded)
                assert report['frozen_encoding_detached']
            loss,parts=runtime.loss(encoded);forward=stamp();optim.backward(loss);backward=stamp()
            for key,left,right in [('io_augmentation',begin,loaded),('encoders_prefill',loaded,encoded_at),('forward',encoded_at,forward),('backward',forward,backward)]:totals[key]+=right-left
            for j,(sample,decision,(index,ordinal)) in enumerate(zip(samples,decisions,positions)):
                trace.append({'index':index,'ordinal':ordinal,'identity':sample['identity'],'timestep':[t[j:j+1].tolist() for t in encoded[4]],
                              'noise_target_sha256':digest([t[j:j+1] for t in encoded[3]]),'decisions':{k:bool(v) for k,v in decision.items()}})
                for k,v in decision.items():decisions_count[k]+=int(v)
            losses.append([float(x.detach()) for x in parts])
            assert all(p.grad is None for p in runtime.prefix.parameters())
            assert all(p.grad is None for p in runtime.model.parameters() if not p.requires_grad)
            del encoded,loss,parts,sample,samples,gens,decisions
        batches.close()
        before={n:p.detach().clone() for n,p in named.items()}
        optstart=stamp();stats=optim.step();done=stamp()
        families=(('projection','theta','vlm_k','vlm_v') if runtime.adapter.topology==TOPOLOGY_V1
                  else ('projection','gate','residual') if runtime.adapter.topology==TOPOLOGY_V3
                  else ('projection','gate'))
        changed={family:sum(int((p!=before[n]).sum()) for n,p in named.items() if family in n) for family in families}
        del before
        row={'label':label,'update':optim.update-1,'warmup':optim.update==1,'total_s':done-start,'components_s':totals,
             'allreduce_optimizer_s':done-optstart,**stats,'loss_mean':np_mean(losses),'trace':trace,'dropouts':decisions_count,
             'changed_forward_elements':changed,'scheduled_gain':gain,'effective_gains':runtime.adapter.effective_gains(),
             'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()}
        with open(out/f'updates_rank{rank}.jsonl','a') as log:
            log.write(json.dumps(row)+'\n');log.flush()
        if a.mode=='pilot':report['updates'].append(row)
        else:report['updates']=[row]
        save();print(json.dumps({k:v for k,v in row.items() if k!='trace'}),flush=True)
        return row
    if a.mode=='pilot':
        update('warmup')
        save_checkpoint(out/'checkpoint_update1',optim,stream,provenance)
        expected=update('uninterrupted_update1');state_digest=digest(optim.state_dict())
        load_checkpoint(out/'checkpoint_update1',optim,stream,provenance)
        replay=update('resumed_update1')
        report['resume']={'next_samples_noise_decisions_exact':expected['trace']==replay['trace'],
                          'loss_exact':expected['loss_mean']==replay['loss_mean'],'lr_exact':expected['lr']==replay['lr'],
                          'adapter_master_optimizer_scheduler_exact':state_digest==digest(optim.state_dict())}
        save();assert all(report['resume'].values())
    else:
        def validate():
            if dist.is_initialized():dist.barrier()
            start=time.perf_counter()
            metrics=evaluate(runtime,val,config,validation_indices(val)[rank::world])
            metrics.update(update=optim.update,rank=rank,elapsed_s=time.perf_counter()-start)
            collected=[None]*world
            if dist.is_initialized():dist.all_gather_object(collected,metrics)
            else:collected=[metrics]
            if rank==0:
                metrics={'update':optim.update,'ranks':collected,
                    'heldout_windows':sum(x['heldout_windows'] for x in collected),
                    'gate_effective_min_max':collected[0]['gate_effective_min_max'],
                    'scientific_auto_stop':False}
                with open(out/f'validation_update{optim.update}.json','x') as f:json.dump(metrics,f,indent=2)
                report['latest_validation']={'update':optim.update,'heldout_windows':metrics['heldout_windows'],
                    'gate_effective_min_max':metrics['gate_effective_min_max']};save()
            if dist.is_initialized():dist.barrier()
        validate()
        while optim.update<min(a.updates,config.total_updates):
            update('train')
            if optim.update%100==0:save_checkpoint(out/f'checkpoint_update{optim.update}',optim,stream,provenance)
            if optim.update%a.validate_every==0:validate()
        if not (out/f'checkpoint_update{optim.update}').exists():
            save_checkpoint(out/f'checkpoint_update{optim.update}',optim,stream,provenance)
        if optim.update%a.validate_every:validate()
    # Fixed held-out observations/noise; no training-state RNG/sampler changes.
    if rank==0:
        rng=capture_rng();checks=[]
        with torch.no_grad():
            for i in range(0,len(val),max(1,len(val)//3)):
                for clip_drop in (False,True):
                    for vlm_on in (True,False):
                        gen=generator(config.seed,'validation',i)
                        sample=val.get(i,gen,False,False)
                        dec={k:torch.zeros(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')};dec['clip'].fill_(clip_drop)
                        gates=runtime.adapter.gate_state()
                        if not vlm_on:runtime.adapter.disable_vlm()
                        try:
                            encoded=runtime.encode(sample,gen,dec,config);loss,parts=runtime.loss(encoded)
                            checks.append({'identity':sample['identity'],'clip_dropped':clip_drop,'vlm_on':vlm_on,'losses':[float(x.detach()) for x in parts]})
                        finally:
                            runtime.adapter.apply_gate_state(gates)
                        del encoded,loss,parts
        # Force all selective paths once, independently of the deliberately
        # tiny probabilities in the first three warmup diagnostic updates.
        full_gen=generator(config.seed,'full_dropout_acceptance')
        full_sample=val.get(0,full_gen,True,True)
        full_decisions={k:torch.ones(1,dtype=torch.bool) for k in ('photo','style','clip','text','edge')}
        encoded=runtime.encode(full_sample,full_gen,full_decisions,config)
        loss,parts=runtime.loss(encoded);loss.backward()
        report['full_dropout_backward']={'finite_loss':bool(torch.isfinite(loss)),
            'all_adapter_gradients_finite':all(p.grad is not None and torch.isfinite(p.grad).all() for p in named.values()),
            'action_text_retained':bool(encoded[2]['context_mask'][:,:-1].any()),
            'depth_text_dropped':not bool(encoded[2]['depth_context_mask'][:,:-1].any()),
            'proprio_retained':bool(encoded[2]['depth_context_mask'][:,-1].all())}
        assert all(report['full_dropout_backward'].values())
        for parameter in named.values():parameter.grad=None
        del encoded,loss,parts
        restore_rng(rng);report['heldout_diagnostics']=checks
        report['frozen_after']=frozen_digest(runtime.model,runtime.prefix)
        assert report['frozen_before']==report['frozen_after']
        gains=runtime.adapter.effective_gains()
        report['gate_min_max']=[min(gains),max(gains)]
        report['topology']=runtime.adapter.topology
    checked_trainables(runtime.adapter,runtime.model,runtime.prefix)
    report['status']='PASS_BOUNDED_S1_ENGINEERING' if a.mode=='pilot' else 'TRAINING_STOP_REACHED';save()
    if dist.is_initialized():dist.barrier();dist.destroy_process_group()


def np_mean(rows):
    return [sum(row[i] for row in rows)/len(rows) for i in range(len(rows[0]))]


if __name__=='__main__':main()
