import json,tempfile,unittest,sys
from pathlib import Path
import torch
from s1_elastic import CheckpointStore,GlobalSampler,atomic_json
from s1_logic import S1Config,sha256
from s1_split_v3 import FORMAT
from s1_split_bundle import create_base
from s1_v3_transport import stage,verify,merge,model_inventory
from test_s1_split import sample_state


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()

    def fixture(self):
        c=S1Config(**json.loads(Path(__file__).with_name('s1_config_port_v3.json').read_text()))
        state=sample_state(5);m=state['optim']['master']
        m.update({'residual.scale':torch.zeros(4,1280),'residual.shift':torch.zeros(4,1280),
                  'residual.down':torch.randn(4,1280,8),'residual.up':torch.zeros(4,8,1280),
                  'prefix.test_weight':torch.randn(2,3)})
        values=[torch.nn.Parameter(v.clone()) for v in m.values()]
        opt=torch.optim.AdamW([{'params':values[:-1]},{'params':values[-1:]}],lr=1e-4).state_dict()
        for i,v in enumerate(m.values()):opt['state'][i]={'step':torch.tensor(5.),'exp_avg':torch.full_like(v,.01),'exp_avg_sq':torch.full_like(v,.02)}
        state['optim'].update(optimizer=opt,config=c.as_dict(),unused=[])
        sampler=GlobalSampler(2053,c.seed)
        for _ in range(5):sampler.next_update()
        state['sampler']=sampler.state_dict()
        store=CheckpointStore(self.root/'run',create=True,checkpoint_format=FORMAT)
        receipt=self.root/'calibration.json';receipt.write_text('{"test":true}')
        policy={'calibration_receipt':str(receipt),'calibration_receipt_sha256':sha256(receipt)}
        atomic_json(store.root/'run_policy.json',policy)
        store.set_base({'config':c.as_dict(),'source':{},'run_policy':policy,'frozen_loaded_weights_sha256':'a'*64,
                        'data_manifest':{'sha256':'b'*64},'prefix_manifest':{'sha256':'c'*64}})
        pending=store.begin(5,1);store.write_state(pending,state);store.write(pending,'rng_0.pt',{'test':True});cp=store.commit(pending)
        base=self.root/'base';create_base(store.root,base,{'test':{'uri':'https://example.com/model','sha256':'a'*64}})
        package=self.root/'package';stage(store.root,cp,package)
        return store,cp,state,base,package

    def test_model_shards_merge_exact_and_cannot_masquerade_as_resume(self):
        store,cp,state,base,package=self.fixture()
        manifest,_=verify(base,package)
        self.assertFalse(manifest['exact_training_resume'])
        self.assertFalse(list(package.glob('adam_*.pt')))
        snapshot=self.root/'snapshot';merge(base,package,snapshot)
        sys.path.insert(0,str(Path(__file__).parent/'evaluation'))
        from verify_snapshot import verify_snapshot
        payload,report=verify_snapshot(snapshot,committed=cp)
        self.assertTrue(report['exact_source_master_match'])
        self.assertEqual(payload['gain'],.9)
        self.assertTrue(torch.equal(payload['prefix']['test_weight'],state['optim']['master']['prefix.test_weight']))
        with self.assertRaises((ValueError,FileNotFoundError)):store.read_state(package)

    def test_optimizer_file_is_never_allowed_in_remote_package(self):
        _,_,_,base,package=self.fixture()
        (package/'adam_00000.pt').write_bytes(b'not allowed')
        with self.assertRaisesRegex(ValueError,'optimizer uploads'):verify(base,package)
        with self.assertRaisesRegex(ValueError,'non-model upload'):model_inventory(package)

    def test_full_local_resume_bundle_preserves_optimizer(self):
        store,cp,state,base,_=self.fixture()
        from s1_split_bundle import stage_checkpoint,restore
        local=self.root/'full_local';stage_checkpoint(store.root,cp,local)
        dest=self.root/'restored';receipt=restore(base,local,dest)
        self.assertTrue(receipt['all_resume_state_included'])
        restored=CheckpointStore(dest);got=restored.read_state(restored.latest())
        from test_s1_split import equal
        equal(got['optim'],state['optim']);equal(got['sampler'],state['sampler'])


if __name__=='__main__':
    torch.set_num_threads(2);unittest.main()
