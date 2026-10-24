"""Offline test of committed, sample-weighted SFT metrics. No W&B connection."""
import json
import tempfile
from pathlib import Path
from sft_wandb import collect_events, file_hash


def write(path,value):path.write_text(json.dumps(value))


def main():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);cp=root/'checkpoint_00000505';cp.mkdir()
        write(root/'owner.json',{'run_id':'test-sft'})
        write(root/'base.json',{'test':True});write(root/'latest.json',{'name':cp.name,'step':505})
        (cp/'state.pt').write_bytes(b'fake-test-payload')
        write(cp/'manifest.json',{'run_id':'test-sft','step':505,'base_sha256':file_hash(root/'base.json'),
                                 'files':{'state.pt':{'bytes':(cp/'state.pt').stat().st_size}}})
        write(cp/'COMPLETE.json',{'manifest_sha256':file_hash(cp/'manifest.json')})
        attempt=root/'attempt_test';attempt.mkdir();write(attempt/'launch.json',{'time':1,'gpus':['a','b','c']})
        counts=[342,341,341]
        for rank,count in enumerate(counts):
            rows=[]
            for step in range(501,507): #506 is uncommitted and must not publish.
                parts=[999.,float(rank+1),float(2*rank+1),.5]
                total=parts[1]+parts[3]+.1*parts[2]
                rows.append({'step':step,'sft_step':step-500,'world':3,'rank':rank,'global_batch':1024,
                    'global_cursor':step*1024,'local_samples':count,'local_loss_sum':total*count,
                    'grad_norm':1.,'seconds':10.+rank,'lr':.1,'lr_groups':{'adapter':.1,'action':.01},
                    'objective_parts_mean':parts,'peak_allocated':1024,'peak_reserved':2048})
            (attempt/f'updates_rank{rank}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        cap,events=collect_events(root)
        assert cap==505 and 'train:506' not in events
        row=events['train:505']
        expected=sum((rank+1)*count for rank,count in enumerate(counts))/1024
        assert row['train/action_flow']==expected and row['sft_step']==5
        assert row['train/weighted_depth_flow']==0 and row['train/update_seconds']==12
        assert abs(row['train/total_loss']-(row['train/action_flow']+.5+.1*row['train/depth_anchor']))<1e-12
        print(json.dumps({'status':'PASS_SFT_METRICS','sample_weighted':True,'uncommitted_tail_excluded':True,
                          'depth_pseudo_supervision_weight':0.,'depth_distillation_weight':.1}))


if __name__=='__main__':main()
