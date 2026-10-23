import copy
from dataclasses import replace
import json
from pathlib import Path
import random
import tempfile
import unittest
import numpy as np
import torch
from s1_logic import *
from s1_optim import MasterOptimizer,save_checkpoint,load_checkpoint,checked_trainables
from s1_data import split_episodes,photometric,style_condition,CleanWindows
from s1_calibration import table_geometry,table_projection,fit_table,fit_view_scale,VIEW_SCALE_SETTINGS


class LogicTests(unittest.TestCase):
    def test_causal_first_terminal_short(self):
        for length in (1,2,10,33,81):
            for t in range(length):
                w=window_indices(length,t)
                self.assertEqual(len(w['history']),5)
                self.assertTrue((w['history']<=t).all())
                self.assertEqual(w['history'][-1],t)
                self.assertEqual(w['state'],t)
                self.assertEqual(w['action'][0],min(t+1,length-1))
                self.assertEqual(w['depth'][0],t)
                self.assertEqual(int(w['action_valid'].sum()),min(32,length-t-1))
        self.assertEqual(window_indices(81,0)['history'].tolist(),[0]*5)

    def test_conservative_latent_padding(self):
        for real in range(1,10):
            valid=torch.arange(9)[None]<real
            self.assertEqual(latent_valid(valid).tolist(),[[True,real>=5,real>=9]])
        with self.assertRaises(ValueError):latent_valid(torch.tensor([[1,0,1,0,0,0,0,0,0]],dtype=torch.bool))

    def test_valid_element_normalization(self):
        pred=torch.tensor([[[1.,1.],[2.,2.],[999.,999.]]],requires_grad=True)
        loss=masked_mse(pred,torch.zeros_like(pred),torch.tensor([[1,1,0]],dtype=torch.bool),1)
        self.assertEqual(loss.item(),2.5);loss.backward()
        self.assertTrue(torch.equal(pred.grad[:,2],torch.zeros_like(pred.grad[:,2])))
        self.assertEqual(masked_mse(pred,pred,torch.zeros(1,3,dtype=torch.bool),1).item(),0.)
        depth=torch.ones(2,16,3,2,2)
        self.assertTrue(torch.equal(masked_mse(depth,depth*0,torch.tensor([[1,0,0],[1,1,0]],dtype=torch.bool),2),torch.ones(2)))

    def test_selective_masks(self):
        original=torch.ones(2,129,dtype=torch.bool);drop=torch.tensor([1,0],dtype=torch.bool)
        result=depth_text_mask(original,drop)
        self.assertTrue(result[0,-1]);self.assertFalse(result[0,:-1].any())
        self.assertTrue(original.all());self.assertTrue(result[1].all())
        base=torch.ones(9,9,dtype=torch.bool)
        edges=depth_rgb_edge_mask(base,2,3,4,drop)
        self.assertFalse(edges[0,3:7,:3].any())
        self.assertTrue(edges[0,7:].all());self.assertTrue(edges[0,:3].all());self.assertTrue(edges[1].all())

    def test_schedule_ramp(self):
        c=S1Config()
        self.assertAlmostEqual(c.lr_for_update(0),5e-7)
        self.assertAlmostEqual(c.lr_for_update(199),1e-4)
        self.assertAlmostEqual(c.lr_for_update(2999),2e-5)
        d=c.decisions(0,generator(0))
        self.assertTrue(d['photo']);self.assertTrue(all(not d[k] for k in ('style','clip','text','edge')))
        self.assertEqual(c.ramp(150),.5)

    def test_objective_config_keeps_legacy_provenance(self):
        legacy=json.loads(Path(__file__).with_name('s1_config_elastic_b8.json').read_text())
        self.assertEqual(S1Config(**legacy).as_dict(),{**S1Config().as_dict(),**legacy})
        self.assertFalse(any(k in S1Config().as_dict() for k in ('lambda_depth','anchor_action','lora_bound')))
        self.assertFalse(S1Config().uses_star_anchor)
        fix=S1Config(**json.loads(Path(__file__).with_name('s1_config_fix_b8.json').read_text()))
        self.assertEqual((fix.lambda_depth,fix.lambda_action,fix.anchor_action,fix.lora_bound),(0.,1.,1.,1.))
        self.assertTrue(fix.uses_star_anchor);self.assertEqual(S1Config(**fix.as_dict()),fix)
        for bad in ({'lambda_depth':-1.},{'lambda_action':0.},{'lora_bound':0.},{'anchor_action':float('nan')}):
            with self.assertRaises(ValueError):S1Config(**bad)

    def test_runtime_loss_weights_and_star_anchor(self):
        import s1_runtime
        class Unit:
            def training_weight(self,t):return torch.ones_like(t)
        calls=[]
        def fake_predict(model,*,vlm_payload=None,**args):
            calls.append((vlm_payload is not None,sorted(args)))
            # Adapted model: depth 1, action 3; original Star: depth 0, action 1.
            return (torch.full((1,2),1. if vlm_payload is not None else 0.),
                    torch.full((1,2),3. if vlm_payload is not None else 1.))
        runtime=object.__new__(s1_runtime.S1Runtime);runtime.model=None
        runtime.adapter=type('Adapter',(),{'payload':lambda self,h,m:('vlm',)})()
        args={'depth':0,'depth_context_mask':0,'depth_clip_keep':0,'drop_depth_rgb_edge':0}
        encoded=(None,None,args,(torch.zeros(1,2),torch.zeros(1,2)),(torch.zeros(1),torch.zeros(1)),(Unit(),Unit()),None)
        original=s1_runtime.predict_noise;s1_runtime.predict_noise=fake_predict
        try:
            runtime.config=None
            loss,parts=runtime.loss(encoded)
            self.assertEqual(float(loss),10.);self.assertEqual(len(parts),2);self.assertEqual(len(calls),1)
            loss,parts=runtime.loss(encoded,report_anchor=True)  # reported, not trained on
            self.assertEqual(float(loss),10.);self.assertEqual([float(x) for x in parts],[1.,9.,1.,4.])
            self.assertEqual(calls[-1],(False,['depth']))  # Star reference drops train-only dropouts
            runtime.config=S1Config(lambda_depth=0.,anchor_action=2.,lora_bound=1.)
            loss,parts=runtime.loss(encoded)
            self.assertEqual(float(loss),9.+2*4.);self.assertEqual(len(parts),4)
        finally:
            s1_runtime.predict_noise=original

    def test_rank_sampling_coverage_resume(self):
        streams=[SampleStream(128,17,r,4) for r in range(4)]
        records=[s.next() for _ in range(32) for s in streams]
        self.assertEqual(len(set(x[0] for x in records)),128)
        self.assertEqual([x[1] for x in records],list(range(128)))
        for s in streams:
            state=s.state_dict(); expected=[s.next() for _ in range(10)];s.load_state_dict(state)
            self.assertEqual(expected,[s.next() for _ in range(10)])

    def test_heldout_episodes(self):
        records=[{'task':t,'episode':e} for t in ('a','b') for e in range(50)]
        train,val=split_episodes(records)
        self.assertEqual((len(train),len(val)),(90,10))
        self.assertFalse({(r['task'],r['episode']) for r in train}&{(r['task'],r['episode']) for r in val})
        self.assertEqual(split_episodes(list(reversed(records))),(train,val))

    def test_photo_stateless_and_condition_only(self):
        rgb=torch.randint(0,256,(3,5,3,32,32),dtype=torch.uint8)
        a=photometric(rgb,generator(11));b=photometric(rgb,generator(11))
        self.assertTrue(torch.equal(a,b));self.assertEqual(a.shape,rgb.shape)
        d=torch.ones(3,1,32,32);out=style_condition(d,generator(2))
        self.assertTrue(torch.equal(d,torch.ones_like(d)));self.assertFalse(torch.equal(d,out))

    def test_loader_future_rgb_and_terminal_contract(self):
        import h5py
        from s1_data import RELEASE,CAMERAS
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);file=base/'episode.hdf5';inst=base/'instruction.json';dep=base/'depth.pt'
            with h5py.File(file,'w') as h:
                h.create_dataset('joint_action/vector',data=np.arange(3*14,dtype=np.float32).reshape(3,14))
                for cam in CAMERAS:
                    h.create_dataset('observation/'+cam+'/rgb',data=np.stack([np.full((8,8,3),i*30,np.uint8) for i in range(3)]))
            inst.write_text(json.dumps({'seen':['same instruction']}))
            torch.save({'source_sha256':sha256(file),'units':'meters','frames':[0,1,2],
                        'depth_m':torch.ones(3,3,8,8),'calibration_accepted':True},dep)
            record={'task':'synthetic','episode':0,'phase':'aloha-agilex_clean_50','split':'train',
                    'path':str(file),'instruction_path':str(inst),'depth_path':str(dep)}
            record.update({k+'_sha256':sha256(record[k]) for k in ('path','instruction_path','depth_path')})
            manifest=base/'manifest.json';manifest.write_text(json.dumps({'revision':RELEASE,'episodes':[record]}))
            dataset=CleanWindows(manifest,'train','unused',decode=lambda x,_:x)
            first=dataset.get(0,generator(0));last=dataset.get(2,generator(0))
            self.assertEqual(first['history'].shape,(3,5,384,320))
            self.assertEqual(first['condition'].shape,(1,384,320))
            self.assertEqual(first['depth'].shape,(1,9,384,320))
            self.assertEqual(first['action_valid'].sum(),2);self.assertEqual(last['action_valid'].sum(),0)
            self.assertTrue(torch.equal(first['state'],torch.arange(14,dtype=torch.float32)))
            self.assertTrue(torch.equal(first['actions'][0],torch.arange(14,28,dtype=torch.float32)))
            with h5py.File(file,'r+') as h:
                for cam in CAMERAS:h['observation/'+cam+'/rgb'][1:]=255
            after=dataset.get(0,generator(0))
            self.assertTrue(torch.equal(first['history'],after['history']))
            self.assertTrue(torch.equal(first['current_rgb'],after['current_rgb']))
            with self.assertRaises(ValueError):CleanWindows(manifest,'train','unused',decode=lambda x,_:x)
            raw=base/'raw.pt';current_hash=sha256(file)
            torch.save({'source_sha256':current_hash,'units':'meters','frames':[0,1,2],
                        'depth_m':torch.ones(3,3,8,8),'calibration_accepted':False,
                        'target_kind':'raw_rgb_teacher_metric_depth','recipe_sha256':'f'*64},raw)
            record.update(path_sha256=current_hash,depth_path=str(raw),depth_path_sha256=sha256(raw))
            manifest.write_text(json.dumps({'revision':RELEASE,'episodes':[record]}))
            with self.assertRaises(ValueError):CleanWindows(manifest,'train','unused',decode=lambda x,_:x)
            manifest.write_text(json.dumps({'revision':RELEASE,'approved_raw_recipe_sha256':'f'*64,'episodes':[record]}))
            accepted=CleanWindows(manifest,'train','unused',decode=lambda x,_:x)
            self.assertEqual(accepted.approved_raw_recipe,'f'*64)
            manifest.write_text(json.dumps({'revision':RELEASE,'approved_raw_recipe_sha256':'e'*64,'episodes':[record]}))
            with self.assertRaises(ValueError):CleanWindows(manifest,'train','unused',decode=lambda x,_:x)


    def test_recover_published_sidecar_without_receipt(self):
        from recover_depth_sidecars import recover_sidecars
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'task').mkdir();recipe=root/'recipe.json';recipe.write_text('{}')
            manifest=root/'manifest.json';manifest.write_text(json.dumps({'episodes':[{'task':'task','episode':0,'sha256':'a'*64}]}))
            output=root/'task/episode0.pt'
            torch.save({'source_sha256':'a'*64,'recipe_sha256':sha256(recipe),'units':'meters','target_kind':'raw_rgb_teacher_metric_depth',
                        'frames':[0],'depth_m':torch.ones(3,1,240,320,dtype=torch.float16)},output)
            before=sha256(output);self.assertEqual(recover_sidecars(root,manifest),[str(output)])
            self.assertEqual(sha256(output),before);self.assertEqual(recover_sidecars(root,manifest),[])
            receipt=json.loads(output.with_suffix('.json').read_text())
            self.assertEqual(receipt['output_sha256'],before)
            self.assertTrue(receipt['recovered_after_receipt_interruption'])

    def test_exact_parameter_allowlist(self):
        class Fake(torch.nn.Module):
            def __init__(self):
                super().__init__();self.projection=torch.nn.Linear(2,2)
                self.layers=torch.nn.ModuleList()
                for _ in range(40):
                    layer=torch.nn.Module();layer.theta=torch.nn.Parameter(torch.zeros(()))
                    for branch in ('vlm_k','vlm_v'):
                        module=torch.nn.Module();module.a=torch.nn.Linear(2,1,bias=False);module.b=torch.nn.Linear(1,2,bias=False)
                        setattr(layer,branch,module)
                    self.layers.append(layer)
        model=Fake();self.assertEqual(len(checked_trainables(model)),202)
        model.proprio=torch.nn.Linear(2,2)
        with self.assertRaises(ValueError):checked_trainables(model)

    def test_accumulation_matches_large_batch(self):
        c=replace(S1Config(),accumulation=4,max_grad_norm=1e6)
        a=torch.nn.Linear(3,2);b=copy.deepcopy(a)
        opt=MasterOptimizer(dict(a.named_parameters()),c)
        ref=torch.optim.AdamW(b.parameters(),lr=c.lr_for_update(0),betas=(c.beta1,c.beta2),weight_decay=c.weight_decay)
        x=torch.randn(4,3);y=torch.randn(4,2)
        for i in range(4):opt.backward((a(x[i:i+1])-y[i:i+1]).square().mean())
        opt.step();(b(x)-y).square().mean().backward();ref.step()
        for p,q in zip(a.parameters(),b.parameters()):torch.testing.assert_close(p,q,rtol=1e-6,atol=1e-7)

    def test_interrupted_resume_full_state(self):
        c=replace(S1Config(),accumulation=2)
        model=torch.nn.Linear(3,2);opt=MasterOptimizer(dict(model.named_parameters()),c);stream=SampleStream(19,42)
        def update():
            trace=[]
            for _ in range(c.accumulation):
                idx,ordinal=stream.next();gen=generator(c.seed,ordinal)
                x=torch.randn(1,3,generator=gen);y=torch.randn(1,2,generator=gen)
                # Capture both explicit and global RNG consumers.
                trace.append((idx,ordinal,x.tolist(),random.random(),float(np.random.rand()),float(torch.rand(()))))
                opt.backward((model(x)-y).square().mean())
            trace.append(opt.step());return trace
        update()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'checkpoint';save_checkpoint(path,opt,stream,{'data':'test'})
            trace=update();expected=copy.deepcopy(opt.state_dict())
            with torch.no_grad():model.weight.add_(5)
            load_checkpoint(path,opt,stream,{'data':'test'})
            self.assertEqual(trace,update())
            actual=opt.state_dict()
            for n in expected['master']:self.assertTrue(torch.equal(expected['master'][n],actual['master'][n]))
            for pid,state in expected['optimizer']['state'].items():
                for k,v in state.items():self.assertTrue(torch.equal(v,actual['optimizer']['state'][pid][k]))
            with self.assertRaises(ValueError):load_checkpoint(path,opt,stream,{'data':'wrong'})
            with self.assertRaises(FileExistsError):save_checkpoint(path,opt,stream,{'data':'test'})

    def test_fp32_master_preserves_sub_bf16_updates(self):
        c=replace(S1Config(),accumulation=1)
        p=torch.nn.Parameter(torch.ones(1,dtype=torch.bfloat16))
        opt=MasterOptimizer({'x':p},c)
        opt.backward(p.float().sum());opt.step()
        self.assertLess(opt.master['x'].item(),1.)
        self.assertEqual(opt.master['x'].dtype,torch.float32)
        self.assertEqual(opt.optimizer.state[opt.master['x']]['exp_avg'].dtype,torch.float32)

    def test_camera_geometry_and_rejection(self):
        k=np.array([[200.,0,160],[0,200,120],[0,0,1]])
        # Camera above table looking down: CV world transform.
        pose=np.diag([1.,-1.,-1.,1.]);pose[:3,3]=[0,0,1.8]
        e=np.linalg.inv(pose);gl=pose@np.diag([1.,-1.,-1.,1.])
        z,roi,_,_,report=table_projection(k,e,gl,240,320,table_geometry('click_bell'))
        self.assertLess(report['pixel_roundtrip_max'],1e-8)
        self.assertTrue(roi.any())
        self.assertAlmostEqual(table_geometry('place_dual_shoes')['height'],.64)
        _,fit=fit_table(z,k,e,gl,'click_bell')
        self.assertFalse(fit['accepted']) # Frontoparallel: scale+offset underdetermined.
        with self.assertRaises(ValueError):table_projection(k,e,gl+1,240,320,table_geometry('click_bell'))

    def test_view_scale_prefers_table_over_higher_surface(self):
        k,e,gl,depth,box_share=synthetic_head_view()
        self.assertGreater(box_share,.3) # The box top is a real competing plane.
        scale,report=fit_view_scale(depth*2.5,k,e,gl,'click_bell')
        self.assertEqual(report['plane'],'table')
        self.assertAlmostEqual(scale,.4,delta=.008)
        # Spurious horizontal surfaces solve to larger scales; argmax can land there.
        self.assertGreater(plane_mode_scale_argmax(depth*2.5,k,e,gl),scale)
        none,_=fit_view_scale(np.full_like(depth,np.nan),k,e,gl,'click_bell')
        self.assertIsNone(none)

    def test_scale_sidecar_writer_and_loader(self):
        import h5py
        from s1_data import RELEASE,CAMERAS
        from calibrate_depth_sidecars import calibrate_episode
        k,e,gl,depth,_=synthetic_head_view()
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);file=base/'episode0.hdf5';inst=base/'instruction.json';raw=base/'episode0.pt'
            with h5py.File(file,'w') as h:
                h.create_dataset('joint_action/vector',data=np.zeros((3,14),np.float32))
                for cam in CAMERAS:
                    h.create_dataset('observation/'+cam+'/rgb',data=np.zeros((3,8,8,3),np.uint8))
                    for name,value in (('intrinsic_cv',k),('extrinsic_cv',e[:3]),('cam2world_gl',gl)):
                        h.create_dataset('observation/'+cam+'/'+name,data=np.repeat(value[None],3,0).astype(np.float32))
            inst.write_text(json.dumps({'seen':['same instruction']}))
            torch.save({'source_sha256':sha256(file),'units':'meters','frames':[0,1,2],'calibration_accepted':False,
                        'target_kind':'raw_rgb_teacher_metric_depth','recipe_sha256':'f'*64,
                        'depth_m':torch.from_numpy(depth*2.5).float()[None,None].repeat(3,3,1,1)},raw)
            out=base/'scales/click_bell/episode0.scale.pt'
            summary=calibrate_episode('click_bell',file,raw,out)
            self.assertEqual(summary['fallback'],0)
            self.assertLess(max(summary['over_1p5m_scaled']),max(summary['over_1p5m_raw']))
            with self.assertRaises(FileExistsError):calibrate_episode('click_bell',file,raw,out)
            record={'task':'click_bell','episode':0,'phase':'aloha-agilex_clean_50','split':'train',
                    'path':str(file),'instruction_path':str(inst),'depth_path':str(raw),'depth_scale_path':str(out)}
            record.update({k+'_sha256':sha256(record[k]) for k in ('path','instruction_path','depth_path','depth_scale_path')})
            manifest=base/'manifest.json'
            manifest.write_text(json.dumps({'revision':RELEASE,'approved_raw_recipe_sha256':'f'*64,'episodes':[record]}))
            dataset=CleanWindows(manifest,'train','unused',decode=lambda x,_:x)
            scaled=torch.from_numpy(depth*2.5).float()*dataset.scale[0][0,0]
            self.assertTrue(torch.allclose(scaled,torch.from_numpy(depth).float(),rtol=.02))
            item=dataset.get(0,generator(0))
            self.assertEqual(item['depth'].shape,(1,9,384,320))
            # Without full-file hashing (non-verifying ranks) the scales still load identically.
            self.assertTrue(torch.equal(CleanWindows(manifest,'train','unused',decode=lambda x,_:x,verify_hashes=False).scale[0],
                                        dataset.scale[0]))
            # A scale bound to a different depth sidecar is refused.
            payload=torch.load(out,weights_only=True);payload['depth_sha256']='0'*64
            torch.save(payload,out);record['depth_scale_path_sha256']=sha256(out)
            manifest.write_text(json.dumps({'revision':RELEASE,'approved_raw_recipe_sha256':'f'*64,'episodes':[record]}))
            with self.assertRaises(ValueError):CleanWindows(manifest,'train','unused',decode=lambda x,_:x)


def synthetic_head_view(height=90,width=120):
    """Head-like camera over the official table with a large box top at .86 m."""
    k=np.array([[100.,0,width/2],[0,100.,height/2],[0,0,1]])
    forward=np.array([0.,np.cos(.9),-np.sin(.9)]);right=np.array([1.,0,0]);down=np.cross(forward,right)
    pose=np.eye(4);pose[:3,:3]=np.stack((right,down,forward),1);pose[:3,3]=[0,-.45,1.35]
    e=np.linalg.inv(pose);gl=pose@np.diag([1.,-1.,-1.,1.])
    yy,xx=np.mgrid[:height,:width]
    rays=np.stack((xx,yy,np.ones_like(xx)),-1)@np.linalg.inv(k).T;direction=rays@pose[:3,:3].T;origin=pose[:3,3]
    depth=np.full((height,width),4.);box=np.zeros((height,width),bool)
    for z,(xs,ys),flag in ((0.,((-9,9),(-9,.4)),False),(.74,((-.6,.6),(-.35,.35)),False),(.86,((-.3,.3),(-.25,.15)),True)):
        t=(z-origin[2])/direction[...,2];p=origin+direction*t[...,None]
        hit=(t>0)&(p[...,0]>xs[0])&(p[...,0]<xs[1])&(p[...,1]>ys[0])&(p[...,1]<ys[1])&(t<depth)
        depth=np.where(hit,t,depth);box=np.where(hit,flag,box)
    return k,e,gl,depth,float(box.mean())


def plane_mode_scale_argmax(depth,k,e,gl):
    settings=dict(VIEW_SCALE_SETTINGS,peak_tau=1.)
    return fit_view_scale(depth,k,e,gl,'click_bell',settings)[0]


if __name__=='__main__':unittest.main()
