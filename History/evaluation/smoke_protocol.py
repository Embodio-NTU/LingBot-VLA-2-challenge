"""Real-model WebSocket contracts: session noise, warmup, missing history, modes."""
import argparse
import json
import pickle
from pathlib import Path
import uuid
import numpy as np
from History.target_memory import TargetEpisodeHistory


def main(a):
    from deploy.websocket_client_policy import WebsocketClientPolicy
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    frames=[]
    for t in range(36):
        with (Path(a.cache)/f'{t}.pkl').open('rb') as f:frames.append(pickle.load(f))
    def obs(t):
        x=frames[t]
        return {'observation.images.cam_high':x['observation']['head_camera']['rgb'],
                'observation.images.cam_left_wrist':x['observation']['left_camera']['rgb'],
                'observation.images.cam_right_wrist':x['observation']['right_camera']['rgb'],
                'observation.state':x['joint_action']['vector'],'task':'click the bell',
                '_executed_step':t,'_executed_since_last':t}
    buffers=TargetEpisodeHistory(kind=a.kind);buffers.reset(frames[0]['joint_action']['vector'])
    request0=dict(obs(0),**buffers.request())
    for t in range(1,36):buffers.append(t,frames[t]['joint_action']['vector'])
    request35=dict(obs(35),**buffers.request())
    responses={};proof={}
    for mode in ['normal','off','shuffle','missing']:
        client=WebsocketClientPolicy(host='127.0.0.1',port=a.port);sid=uuid.uuid4().hex
        def infer(x):return client.infer(dict(x,_eval_session=sid))
        infer(dict(reset=True,robo_name='robotwin',policy_seed=0,_eval_k=35,_history_mode=mode if mode!='missing' else 'normal'))
        first=infer(request0)
        assert not first['history_used'] and first['total_inferences']==1
        if mode=='missing':
            bad={k:v for k,v in request35.items() if k!='history_raw'}
            try:infer(bad)
            except RuntimeError as exc:
                assert 'Missing/nonfinite' in str(exc)
                proof[mode]=dict(expected_error=str(exc))
            else:raise AssertionError('Mature missing history silently bypassed')
            client._ws.close()
            # Failed request closed that connection; explicitly release session.
            cleanup=WebsocketClientPolicy(host='127.0.0.1',port=a.port)
            cleanup.infer(dict(_eval_session=sid,_close_session=True));cleanup._ws.close()
            continue
        second=infer(request35)
        assert second['history_used']==(mode!='off')
        assert second['total_inferences']==2 and second['history_inferences']==int(mode!='off')
        responses[mode]=[first,second]
        infer({'_close_session':True});client._ws.close()
    for mode in ['off','shuffle']:
        assert np.array_equal(responses['normal'][0]['action'],responses[mode][0]['action'])
        assert all(responses['normal'][i]['_noise_sha256']==responses[mode][i]['_noise_sha256'] for i in [0,1])
    normal,off,shuffle=[np.asarray(responses[k][1]['action']) for k in ['normal','off','shuffle']]
    proof.update(passed=True,warmup_actions_exact=True,session_noise_exact=True,
                 trained_history_vs_off_max_abs=float(np.max(np.abs(normal-off))),
                 trained_history_vs_shuffle_max_abs=float(np.max(np.abs(normal-shuffle))))
    if proof['trained_history_vs_off_max_abs']==0:raise AssertionError('Trained branch has no observable action effect on smoke input')
    (out/'result.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--output',required=True);p.add_argument('--port',type=int,required=True)
    p.add_argument('--kind',choices=['target','target_sparse96','target_v2'],default='target')
    main(p.parse_args())
