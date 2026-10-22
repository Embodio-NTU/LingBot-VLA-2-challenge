"""CPU component-wise restoration check using real pilot checkpoints/receipts."""
import argparse,json
from pathlib import Path
import torch
from s1_logic import S1Config,SampleStream
from s1_optim import MasterOptimizer


def compare(expected,actual):
    result={'tensor_count':0,'different_elements':0,'max_abs_difference':0.,'metadata_equal':True}
    def visit(x,y):
        if isinstance(x,torch.Tensor):
            result['tensor_count']+=1
            if not isinstance(y,torch.Tensor) or x.shape!=y.shape or x.dtype!=y.dtype:
                result['metadata_equal']=False;return
            x=x.cpu();y=y.cpu();result['different_elements']+=int((x!=y).sum())
            if x.numel():result['max_abs_difference']=max(result['max_abs_difference'],float((x.double()-y.double()).abs().max()))
        elif isinstance(x,dict):
            if x.keys()!=y.keys():result['metadata_equal']=False;return
            for key in x:visit(x[key],y[key])
        elif isinstance(x,(tuple,list)):
            if len(x)!=len(y):result['metadata_equal']=False;return
            for a,b in zip(x,y):visit(a,b)
        elif x!=y:result['metadata_equal']=False
    visit(expected,actual);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--pilot',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    pilot=Path(a.pilot);reports=[];torch.set_num_threads(4)
    for rank in range(4):
        saved=torch.load(pilot/'checkpoint_update1'/f'rank{rank}.pt',weights_only=False,map_location='cpu')
        state=saved['optim'];config=S1Config(**state['config'])
        named={n:torch.nn.Parameter(torch.zeros_like(p,dtype=torch.float32 if n.endswith('theta') else torch.bfloat16)) for n,p in state['master'].items()}
        optim=MasterOptimizer(named,config);optim.load_state_dict(state)
        actual=optim.state_dict();master=compare(state['master'],actual['master']);adam=compare(state['optimizer'],actual['optimizer'])
        forward=compare({n:p.to(named[n].dtype) for n,p in state['master'].items()},named)
        s=saved['stream'];stream=SampleStream(s['size'],s['seed'],s['rank'],s['world']);stream.load_state_dict(s)
        receipt=json.loads((pilot/f'rank{rank}.json').read_text());trace=receipt['updates'][1]['trace']
        next_samples=[stream.next() for _ in range(config.accumulation)]
        row={'rank':rank,'master_restore':master,'adam_restore':adam,'forward_weights_restore':forward,
             'update_restore_exact':actual['update']==state['update'],'next_lr':config.lr_for_update(optim.update),
             'next_samples_match_actual_uninterrupted_receipt':next_samples==[(x['index'],x['ordinal']) for x in trace],
             'scope':'CPU exact serialized master/Adam/forward/cursor restoration before any backward; CUDA RNG and next noise checked in actual pilot'}
        assert all(x['different_elements']==0 and x['metadata_equal'] for x in (master,adam,forward))
        assert row['update_restore_exact'] and row['next_samples_match_actual_uninterrupted_receipt']
        reports.append(row)
        del optim,named,saved,state,actual
    Path(a.out).write_text(json.dumps({'status':'PASS_EXACT_PRE_BACKWARD_RESTORE','ranks':reports},indent=2))
    print(json.dumps({'status':'PASS_EXACT_PRE_BACKWARD_RESTORE','ranks':4}),flush=True)

if __name__=='__main__':main()
