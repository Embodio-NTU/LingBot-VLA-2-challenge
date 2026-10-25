import json
from pathlib import Path
import tempfile
import unittest
from wandb_logger import collect_events, digest, file_hash

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))

def log(path, values):
    path.write_text(''.join(json.dumps(v) + '\n' for v in values))

class CanonicalHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        save(self.root/'owner.json', {'run_id':'test'})
        save(self.root/'base.json', {'config':{}})
        (self.root/'monitor').mkdir()

    def checkpoint(self, step):
        cp = self.root/('checkpoint_%08d' % step)
        manifest = {'run_id':'test','step':step,'files':{},'base_sha256':file_hash(self.root/'base.json')}
        save(cp/'manifest.json',manifest)
        save(cp/'COMPLETE.json',{'manifest_sha256':file_hash(cp/'manifest.json')})
        save(self.root/'latest.json',{'name':cp.name,'step':step})
        log(self.root/'supervisor.jsonl',[{'event':'checkpoint_decision','step':s} for s in range(0,step+1,5)])

    def attempt(self, name, when, world, steps, means, resume=None):
        a = self.root/name
        save(a/'launch.json',{'time':when,'gpus':['gpu%d'%r for r in range(world)],'command':['--resume'] if resume is not None else []})
        if resume is not None:save(a/'resume_rank0.json',{'step':resume})
        for rank in range(world):
            n=len(range(rank,1024,world))
            log(a/('updates_rank%d.jsonl'%rank),[{'step':s,'world':world,'rank':rank,'global_batch':1024,'global_cursor':s*1024,'local_samples':n,'local_loss_sum':means[rank]*n,'lr':1e-4,'grad_norm':.5,'seconds':2.,'objective_parts_mean':[0.7,means[rank]*0.75,means[rank]*0.25,means[rank]*0.25],'peak_allocated_GiB':100,'peak_reserved_GiB':120,'scheduled_gain':.9,'anchor_action_scale':1.,'prefix_lr':1e-5,'prefix_grad_norm':.6,'unused_prefix_tensors':0} for s in steps])
        return a

    def test_uneven_world_global_mean_and_commit_gate(self):
        self.checkpoint(5)
        self.attempt('attempt_a',1,3,range(1,8),[1.,2.,3.])
        cap,events=collect_events(self.root)
        self.assertEqual(cap,5)
        self.assertEqual(events['train:5']['train/total_loss'],(342+2*341+3*341)/1024)
        self.assertNotIn('train:6',events)
        self.assertEqual(events['train:5']['train/action_flow'],0.75*(342+2*341+3*341)/1024)
        self.assertEqual(events['train:5']['train/action_anchor'],0.25*(342+2*341+3*341)/1024)

    def test_resume_discards_old_uncommitted_tail(self):
        self.checkpoint(10)
        self.attempt('attempt_a',1,3,range(1,10),[999.]*3)
        self.attempt('attempt_b',2,2,range(6,11),[2.,4.],resume=5)
        _,events=collect_events(self.root)
        self.assertEqual(events['train:5']['train/total_loss'],999.)
        self.assertEqual(events['train:6']['train/total_loss'],3.)
        self.assertEqual(len([k for k in events if k.startswith('train:')]),10)

    def test_late_validation_is_separate_and_training_stable(self):
        self.checkpoint(10)
        a=self.attempt('attempt_a',1,1,range(1,11),[2.])
        _,before=collect_events(self.root)
        save(a/'validation_5.json',{'step':5,'ranks':[{'heldout_windows':1,'star_action_deviation_mean':0.01,'star_depth_deviation_mean':.02,'scheduled_gain':.03,'cases':[{'clip_dropped':False,'vlm_on':True,'losses':[.2,.3]}]}]})
        _,after=collect_events(self.root)
        self.assertEqual(digest(before['train:5']),digest(after['train:5']))
        self.assertEqual(after['validation:5']['validation/clip_present/vlm_on/depth_loss'],.2)

    def test_missing_committed_rank_update_rejected(self):
        self.checkpoint(5)
        a=self.attempt('attempt_a',1,2,range(1,6),[1.,1.])
        p=a/'updates_rank1.jsonl';p.write_text(''.join(p.read_text().splitlines(keepends=True)[:-1]))
        with self.assertRaisesRegex(ValueError,'missing updates'):collect_events(self.root)


    def test_decayed_anchor_uses_actual_weight(self):
        self.checkpoint(5)
        a=self.attempt('attempt_a',1,1,range(1,6),[2.])
        path=a/'updates_rank0.jsonl';values=[json.loads(x) for x in path.read_text().splitlines()]
        for row in values:
            row['anchor_action_scale']=.2
            row['local_loss_sum']*=.9
        log(path,values)
        _,events=collect_events(self.root)
        self.assertAlmostEqual(events['train:5']['train/total_loss'],1.8)
        self.assertAlmostEqual(events['train:5']['train/action_anchor_coefficient'],.1)
        self.assertAlmostEqual(events['train:5']['train/weighted_action_anchor'],.05)

    def test_instruction_probe_is_window_weighted(self):
        self.checkpoint(5)
        a=self.attempt('attempt_a',1,1,range(1,6),[1.])
        ranks=[]
        for count,delta in ((2,.1),(1,.4)):
            ranks.append({'heldout_windows':count,'star_action_deviation_mean':.01,'star_depth_deviation_mean':.02,
                'scheduled_gain':.9,'swapped_instruction_windows':count,'swapped_instruction_action_loss_delta':delta,
                'swapped_instruction_depth_loss_delta':delta*2,'swapped_instruction_action_deviation_delta':delta*3,
                'cases':[{'clip_dropped':False,'vlm_on':True,'losses':[.2,.3]}]})
        save(a/'validation_5.json',{'step':5,'ranks':ranks})
        _,events=collect_events(self.root)
        self.assertAlmostEqual(events['validation:5']['validation/swapped_instruction_action_loss_delta'],.2)

if __name__=='__main__':unittest.main()
