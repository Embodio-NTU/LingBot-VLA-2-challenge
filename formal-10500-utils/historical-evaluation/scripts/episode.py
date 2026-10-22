import os,sys,json,time,random,traceback,hashlib,importlib
from pathlib import Path
import numpy as np,yaml
P=Path(os.environ['ABLATION_ROOT']);J=Path(os.environ['JOB_ROOT']);ROOT=Path(os.environ['ROBOTWIN_ROOT']);M=json.loads((P/'manifest.json').read_text());job=json.loads((J/'job.json').read_text())
sys.path.insert(0,str(ROOT/'description/utils'))
from generate_episode_instructions import generate_episode_descriptions
from deploy.websocket_client_policy import WebsocketClientPolicy
import uuid
class Client(WebsocketClientPolicy):
 def __init__(self,*a,**kw):self.sid=uuid.uuid4().hex;super().__init__(*a,**kw)
 def infer(self,obs):return super().infer(dict(obs,_eval_session=self.sid))
def write(p,r):
 with p.open('x') as f:json.dump(r,f,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))
def snapshot(env):return dict(joints=env.get_obs()['joint_action']['vector'].tolist(),actors=[dict(name=a.name,pose=np.r_[a.get_pose().p,a.get_pose().q].tolist()) for a in env.scene.get_all_actors()])
def same(a,b):return len(a['actors'])==len(b['actors']) and np.allclose(a['joints'],b['joints'],atol=1e-5,rtol=0) and all(x['name']==y['name'] and np.allclose(x['pose'],y['pose'],atol=1e-5,rtol=0) for x,y in zip(a['actors'],b['actors']))
def main():
 task,setting,seed=job['task'],job['setting'],job['seed'];kind=job['kind']
 config_name=(M['settings'] if kind=='fp32' else M['k_settings'])[setting]
 cfg=yaml.safe_load((ROOT/'env_cfg/task_config'/f'{config_name}.yml').read_text());cfg.update(task_name=task,task_config=config_name,embodiment_name='aloha-agilex',render_freq=0,save_data=False,collect_data=False,eval_video_log=False,need_plan=True,eval_mode=True,save_path=str(J/'scratch'))
 robot=ROOT/'assets/embodiments/aloha-agilex';rc=yaml.safe_load((robot/'config.yml').read_text());cfg.update(left_robot_file=str(robot),right_robot_file=str(robot),dual_arm_embodied=True,left_embodiment_config=rc,right_embodiment_config=rc)
 env=getattr(importlib.import_module('envs.'+task),task)();client=None;start=time.time();calls=0;steps=0
 def setup(s):random.seed(s);env.setup_demo(now_ep_num=seed,seed=s,is_test=True,**cfg)
 def close():
  try:env.close_env(clear_cache=True)
  except Exception:pass
 try:
  if kind=='case':
   # Exact requested seed. Never skip or replace infeasible scenes.
   setup(seed);info=env.play_once();expert_success=bool(env.plan_success and env.check_success());close();assert expert_success,'Official expert validation did not succeed'
   assert info.get('info') is not None,'Expert did not supply instruction metadata'
   instructions=generate_episode_descriptions(task,[info['info']],10,seed=seed)[0][cfg['eval_instruction']];assert instructions
   instruction=random.Random(f'{seed}:select').choice(instructions)
   setup(seed);initial=snapshot(env)
   r=dict(status='valid',task=task,setting=setting,seed=seed,index=seed,instruction=instruction,instruction_type=cfg['eval_instruction'],policy_seed=0,expert_info=info,expert_success=expert_success,initial_scene=initial,seconds=time.time()-start)
  else:
   manifest=P/'seed_manifests'/f"valid_seeds-r{job['seed_manifest_revision']:03d}.json"
   assert hashlib.sha256(manifest.read_bytes()).hexdigest()==job['seed_manifest_sha256'],'Seed manifest hash mismatch'
   seedmap=json.loads(manifest.read_text())['seeds'];assert seedmap[setting][task][job['episode_index']]==seed,'Unpaired seed assignment'
   casefile=Path(job['case_path']);case=json.loads(casefile.read_text());assert case['status']=='valid' and not case.get('error')
   setup(case['seed']);initial=snapshot(env);assert same(initial,case['initial_scene']),'Paired scene mismatch'
   env.set_instruction(case['instruction']);client=Client(host='127.0.0.1',port=int(os.environ['POLICY_PORT']));meta=client.get_server_metadata()
   assert meta['model']==job['ckpt'] and meta['H']==50 and meta['flow_steps']==10
   assert meta['precision']=='bf16' and meta['vision_attention']=='flash_attention_2'
   assert not any(meta[x] for x in ['temporal_ensemble','rtc','async_inference','policy_action_interpolation'])
   policy_seed=42 if kind=='fp32' else 0
   client.infer(dict(reset=True,robo_name='robotwin',policy_seed=policy_seed))
   action_trace=(J/'inference.jsonl').open('x');first=None
   while env.take_action_cnt<env.step_lim and not env.eval_success:
    obs=env.get_obs();request={'observation.images.cam_high':obs['observation']['head_camera']['rgb'],'observation.images.cam_left_wrist':obs['observation']['left_camera']['rgb'],'observation.images.cam_right_wrist':obs['observation']['right_camera']['rgb'],'observation.state':obs['joint_action']['vector'],'task':case['instruction']}
    if not (J/'inference_started.json').exists():write(J/'inference_started.json',dict(time=time.time(),before_first_policy_request=True))
    response=client.infer(request);actions=np.asarray(response['action']);assert actions.shape==(50,14) and np.isfinite(actions).all()
    if first is None:first=actions[0].tolist()
    calls+=1;before=int(env.take_action_cnt)
    # Receding horizon: discard the suffix, obtain fresh observations on next call.
    for action in actions[:job['k']]:
     if env.take_action_cnt>=env.step_lim or env.eval_success:break
     env.take_action(action)
    executed=int(env.take_action_cnt)-before;assert 0<executed<=job['k']
    action_trace.write(json.dumps(dict(call=calls,step_before=before,executed=executed,discarded=50-executed,noise_sha256=response.get('_noise_sha256'),server_timing=response.get('server_timing')))+'\n');action_trace.flush()
   action_trace.close();steps=int(env.take_action_cnt)
   r=dict(ckpt=job['ckpt'],k=job['k'],setting=setting,task=task,seed=seed,scene_seed=case['seed'],policy_seed=policy_seed,success=int(env.eval_success),status='valid',episode_index=job['episode_index'],seed_manifest_sha256=job['seed_manifest_sha256'],seed_manifest_revision=job['seed_manifest_revision'],vision_attention=meta['vision_attention'],inference_started=True,episode_steps=steps,num_inference_calls=calls,wall_time_s=time.time()-start,step_limit=int(env.step_lim),error=None,H=50,flow_steps=10,precision=meta['precision'],gpu=meta['gpu'],first_action=first,case_sha256=hashlib.sha256(casefile.read_bytes()).hexdigest(),paired_scene_verified=True,instruction=case['instruction'],job_dir=str(J))
  write(J/'result.json',r);print('EPISODE_RESULT',json.dumps(r,default=str),flush=True)
 except BaseException as e:
  traceback.print_exc()
  if kind=='case':r=dict(status='invalid_env',task=task,setting=setting,seed=seed,error=repr(e),seconds=time.time()-start,job_dir=str(J))
  else:r=dict(ckpt=job['ckpt'],k=job['k'],setting=setting,task=task,seed=seed,episode_index=job['episode_index'],status='runtime_error' if (J/'inference_started.json').exists() else 'invalid_env',inference_started=(J/'inference_started.json').exists(),success=0,episode_steps=int(getattr(env,'take_action_cnt',0)),num_inference_calls=calls,wall_time_s=time.time()-start,error=repr(e),job_dir=str(J))
  if not (J/'result.json').exists():write(J/'result.json',r)
 finally:
  close()
  if client:
   try:client.infer({'_close_session':True});client._ws.close()
   except Exception:pass
main()
