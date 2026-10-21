"""One frozen-seed synchronous rollout; external observers only, no executor edits."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import uuid
import numpy as np
import yaml
from History.target_memory import TargetEpisodeHistory
from History.evaluation.motion import motion_metrics


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value,f,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))


def snapshot(env):
    return dict(joints=env.get_obs()['joint_action']['vector'].tolist(),
                actors=[dict(name=a.name,pose=np.r_[a.get_pose().p,a.get_pose().q].tolist())
                        for a in env.scene.get_all_actors()])


def same(a,b):
    return (len(a['actors'])==len(b['actors']) and np.allclose(a['joints'],b['joints'],atol=1e-5,rtol=0)
            and all(x['name']==y['name'] and np.allclose(x['pose'],y['pose'],atol=1e-5,rtol=0)
                    for x,y in zip(a['actors'],b['actors'])))


class Video:
    def __init__(self,path,frame):
        h,w=frame.shape[:2]
        self.frames=0
        self.process=subprocess.Popen(['ffmpeg','-nostdin','-n','-loglevel','error','-f','rawvideo',
            '-pix_fmt','rgb24','-s',f'{w}x{h}','-r','10','-i','pipe:0','-an','-c:v','libx264',
            '-preset','veryfast','-crf','26','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
    def add(self,frame):
        self.process.stdin.write(np.ascontiguousarray(frame[...,:3],dtype=np.uint8).tobytes());self.frames+=1
    def close(self):
        self.process.stdin.close()
        if self.process.wait(timeout=30):raise RuntimeError('Video encoding failed')


def run(a):
    root=Path(a.simulator).resolve();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
    job=json.loads(Path(a.job).read_text());write(out/'job.json',job)
    sys.path.insert(0,str(root));os.chdir(root)
    from deploy.websocket_client_policy import WebsocketClientPolicy
    class Client(WebsocketClientPolicy):
        def __init__(self,*args,**kwargs):self.sid=uuid.uuid4().hex;super().__init__(*args,**kwargs)
        def infer(self,obs):return super().infer(dict(obs,_eval_session=self.sid))
    start=time.time();env=client=video=trace=motion_trace=None;calls=0;steps=0;stage='manifest'
    measured_positions=[];executed_commands=[]
    history=TargetEpisodeHistory()
    result={k:job[k] for k in ['group','model','k','task','setting','seed','episode_index','phase','history_mode']}
    result.update(success=0,H=50,flow_steps=10,policy_seed=0,precision='bf16',moe_backend='robby_fixed_order_v1')
    try:
        manifest=Path(job['seed_manifest']);manifest_hash=hashlib.sha256(manifest.read_bytes()).hexdigest()
        assert manifest_hash==job['seed_manifest_sha256'],'Seed manifest hash mismatch'
        seeds=json.loads(manifest.read_text())['seeds']
        assert seeds[job['setting']][job['task']][job['episode_index']]==job['seed'],'Unpaired seed'
        casefile=Path(job['case_path']);case_hash=hashlib.sha256(casefile.read_bytes()).hexdigest()
        assert case_hash==job['case_sha256'],'Frozen case changed'
        case=json.loads(casefile.read_text())
        assert case['status']=='valid' and not case.get('error') and case['seed']==job['seed']
        cfg_name={'clean':'demo_clean','randomized':'demo_randomized'}[job['setting']]
        cfg=yaml.safe_load((root/'env_cfg/task_config'/f'{cfg_name}.yml').read_text())
        cfg.update(task_name=job['task'],task_config=cfg_name,embodiment_name='aloha-agilex',render_freq=0,
                   save_data=False,collect_data=False,eval_video_log=False,need_plan=True,eval_mode=True,
                   save_path=str(out/'scratch'))
        robot=root/'assets/embodiments/aloha-agilex';rc=yaml.safe_load((robot/'config.yml').read_text())
        from History.evaluation.embodiment import prepare_view
        robot_view=prepare_view(robot,out/'embodiment')
        cfg.update(left_robot_file=str(robot_view),right_robot_file=str(robot_view),dual_arm_embodied=True,
                   left_embodiment_config=rc,right_embodiment_config=rc)
        stage='initialization';random.seed(job['seed'])
        env=getattr(importlib.import_module('envs.'+job['task']),job['task'])()
        env.setup_demo(now_ep_num=job['seed'],seed=job['seed'],is_test=True,**cfg)
        initial=snapshot(env);write(out/'initial_scene.json',initial)
        assert same(initial,case['initial_scene']),'Paired initial scene mismatch'
        env.set_instruction(case['instruction'])
        stage='server_connection';client=Client(host='127.0.0.1',port=a.port);meta=client.get_server_metadata()
        assert meta['model']==job['model'] and meta['H']==50 and meta['flow_steps']==10
        assert meta['precision']=='bf16' and meta['vision_attention']=='flash_attention_2'
        assert meta['moe_backend']=='robby_fixed_order_v1'
        assert not any(meta[k] for k in ['temporal_ensemble','rtc','async_inference','policy_action_interpolation'])
        has_history=meta['history_kind'] in ('target','target_sparse96','target_v2')
        history=TargetEpisodeHistory(kind=meta['history_kind'] if has_history else 'target')
        assert has_history==job['has_history'],'Wrong history model'
        client.infer(dict(reset=True,robo_name='robotwin',policy_seed=0,_eval_k=job['k'],_history_mode=job['history_mode']))
        obs=env.get_obs();history.reset(obs['joint_action']['vector'])
        trace=(out/'inference.jsonl').open('x')
        motion_trace=(out/'executed_motion.jsonl').open('x')
        def record_motion():
            pose=np.asarray([env.get_arm_pose('left'),env.get_arm_pose('right')],dtype=np.float64)
            command=np.asarray(obs['joint_action']['vector'],dtype=np.float64)
            measured_positions.append(pose[:,:3].copy());executed_commands.append(command.copy())
            motion_trace.write(json.dumps(dict(step=steps,measured_endpose=pose.tolist(),drive_target=command.tolist()))+'\n')
        record_motion()
        video=Video(out/'rollout.mp4',obs['observation']['head_camera']['rgb'])
        video.add(obs['observation']['head_camera']['rgb'])
        previous_steps=0
        while env.take_action_cnt<env.step_lim and not env.eval_success:
            request={'observation.images.cam_high':obs['observation']['head_camera']['rgb'],
                     'observation.images.cam_left_wrist':obs['observation']['left_camera']['rgb'],
                     'observation.images.cam_right_wrist':obs['observation']['right_camera']['rgb'],
                     'observation.state':obs['joint_action']['vector'],'task':case['instruction'],
                     '_executed_step':steps,'_executed_since_last':steps-previous_steps}
            if has_history:request.update(history.request())
            stage='inference'
            if calls==0:write(out/'inference_started.json',dict(time=time.time()))
            response=client.infer(request);actions=np.asarray(response['action'])
            assert actions.shape==(50,14) and np.isfinite(actions).all()
            used=bool(response['history_used'])
            assert used==(has_history and history.eligible() and job['history_mode']!='off'),'Unexpected history bypass'
            history.acknowledge(used)
            calls+=1;before=steps;previous_steps=steps
            state_before=np.asarray(obs['joint_action']['vector']).copy()
            stage='execution'
            for action in actions[:job['k']]:
                if env.take_action_cnt>=env.step_lim or env.eval_success:break
                count_before=int(env.take_action_cnt)
                env.take_action(action)  # Official executor, exactly one predicted row.
                assert int(env.take_action_cnt)==count_before+1,'Outer action did not increment once'
                steps+=1;obs=env.get_obs()
                history.append(steps,obs['joint_action']['vector'])
                record_motion()
                video.add(obs['observation']['head_camera']['rgb'])
            executed=steps-before
            assert 0<executed<=job['k'] and steps==int(env.take_action_cnt)
            record=dict(call=calls,step_before=before,executed=executed,discarded=50-executed,
                        history_used=used,noise_sha256=response.get('_noise_sha256'),
                        server_timing=response.get('server_timing'),current_drive_target=state_before,
                        predicted_actions=actions,history_counts=history.metrics())
            trace.write(json.dumps(record,default=lambda x:x.tolist())+'\n');trace.flush()
            motion_trace.flush()
            assert response['total_inferences']==calls and response['history_inferences']==history.used
        stage='finalization';video.close();video=None
        motion=motion_metrics(measured_positions,executed_commands)
        write(out/'motion_metrics.json',motion)
        result.update(status='valid',success=int(env.eval_success),episode_steps=steps,num_inference_calls=calls,
                      step_limit=int(env.step_lim),seed_manifest_sha256=manifest_hash,case_sha256=case_hash,
                      paired_scene_verified=True,instruction=case['instruction'],gpu=meta['gpu'],
                      vision_attention=meta['vision_attention'],history_kind=meta['history_kind'],
                      history_norm_sha256=meta['history_norm_sha256'],motion_metrics=motion,error=None,**history.metrics())
    except BaseException as exc:
        traceback.print_exc()
        # Preserve the existing post-first-inference status convention and explicit stage.
        result.update(status='runtime_error' if (out/'inference_started.json').exists() else 'invalid_env',
                      error=repr(exc),failure_stage=stage,episode_steps=steps,num_inference_calls=calls,
                      **history.metrics())
    finally:
        if trace:trace.close()
        if motion_trace:motion_trace.close()
        if video:
            try:video.close()
            except Exception:traceback.print_exc()
        if env:
            try:env.close_env(clear_cache=True)
            except Exception:traceback.print_exc()
        if client:
            try:client.infer({'_close_session':True});client._ws.close()
            except Exception:traceback.print_exc()
    result.update(wall_time_s=time.time()-start,job_dir=str(out))
    write(out/'result.json',result);print('EPISODE_RESULT',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ['simulator','output','job']:p.add_argument('--'+key,required=True)
    p.add_argument('--port',type=int,required=True)
    run(p.parse_args())
