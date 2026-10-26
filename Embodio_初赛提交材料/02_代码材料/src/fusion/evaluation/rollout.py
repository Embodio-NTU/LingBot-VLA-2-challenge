"""Bounded native RoboTwin rollouts; RGB/K/joints and current aligned GT depth enter the policy.

Uses official expert feasibility check and instruction generation. The bounded
precheck is reported; these engineering episodes are not an official benchmark.
"""
# The parent guard catches Python exceptions and native crashes after policy startup.
import os as _guard_os, sys as _guard_sys
from rollout_review_guard import CHILD_FLAG, guarded_main
if __name__ == '__main__' and not _guard_os.environ.get(CHILD_FLAG):
 raise SystemExit(guarded_main(__file__, _guard_sys.argv[1:]))
import argparse,importlib,json,os,random,sys,time,traceback,hashlib
from pathlib import Path
import numpy as np,yaml
from eval_rpc import Client
p=argparse.ArgumentParser();p.add_argument('--robotwin',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--port',type=int,default=18715);p.add_argument('--config',choices=['demo_clean','demo_randomized'],default='demo_clean');p.add_argument('--seed',type=int,default=100001);p.add_argument('--task',default='adjust_bottle');p.add_argument('--max-actions',type=int,default=None);p.add_argument('--max-expert-attempts',type=int,default=3);p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
root=a.robotwin.resolve();out=a.out.resolve();out.mkdir(exist_ok=False,parents=True)
os.chdir(root);sys.path[:0]=[str(root),str(root/'description/utils')]
from generate_episode_instructions import generate_episode_descriptions
import imageio.v2 as imageio
args=yaml.safe_load((root/'task_config'/f'{a.config}.yml').read_text())
args.update(task_name=a.task,task_config=a.config,ckpt_setting='prism_s1_c2r',policy_name='s1_eval',eval_mode=True,render_freq=0,save_data=False,eval_video_save_dir=None)
args['data_type'].update(rgb=True,qpos=True,depth=True,pointcloud=False,mesh_segmentation=False,actor_segmentation=False)
embodiments=yaml.safe_load((root/'task_config/_embodiment_config.yml').read_text())
assert args['embodiment']==['aloha-agilex']
robot_path=Path(embodiments['aloha-agilex']['file_path']);robot_path=root/robot_path if not robot_path.is_absolute() else robot_path
args.update(left_robot_file=str(robot_path),right_robot_file=str(robot_path),dual_arm_embodied=True)
args['left_embodiment_config']=yaml.safe_load((robot_path/'config.yml').read_text());args['right_embodiment_config']=args['left_embodiment_config']
cameras=yaml.safe_load((root/'task_config/_camera_config.yml').read_text());cam=cameras[args['camera']['head_camera_type']]
args.update(head_camera_h=cam['h'],head_camera_w=cam['w'])
if not a.task.replace('_','').isalnum() or not (root/'envs'/f'{a.task}.py').is_file(): raise ValueError('Unknown task')
Task=getattr(importlib.import_module(f'envs.{a.task}'),a.task)
from expert_review import reviewed_empty_grasp, verify_expert_source
verify_expert_source(root)
from envs.utils.create_actor import UnStableError
report={'status':'RUNNING','scope':'S1 C2R randomized/unseen evaluation','task':a.task,'configuration':a.config,'depth_source':'simulator_ground_truth','instruction_split':'seen' if a.config=='demo_clean' else 'unseen','expert_attempts':[],'chunks':[],'actions_executed':0,'native_gripper_saturation_commands':0}
writer=None;env=None;client=None;stage='initialization'

def set_stage(value):
 global stage
 stage=value
 tmp=out/'stage.tmp';tmp.write_text(json.dumps({'stage':stage,'actions_executed':report['actions_executed']}));tmp.replace(out/'stage.json')

def save():
 tmp=out/'rollout.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(out/'rollout.json')
def gt_depth_m(views,names,audit=None):
 depth=np.stack([views[name]['depth'] for name in names]).astype(np.float32)/1000.0
 if depth.shape!=(3,240,320):
  raise ValueError(f'Wrong aligned RoboTwin GT depth shape: {depth.shape}')
 if audit is not None:
  counts={'nan':int(np.isnan(depth).sum()),'positive_infinity':int(np.isposinf(depth).sum()),
          'negative_infinity':int(np.isneginf(depth).sum()),'below_range':int((depth<0).sum()),
          'above_range':int((depth>1.5).sum())}
  audit['frames_observed']=audit.get('frames_observed',0)+1
  audit['normalization']='upstream_nan_to_num_then_clip_0_1.5m'
  for key,value in counts.items():audit[key]=audit.get(key,0)+value
  if any(counts.values()) and 'first_sanitized_frame' not in audit:
   audit['first_sanitized_frame']={'observation_index':audit['frames_observed']-1,**counts}
 # Match RobotWinDepthVideoDataset._normalize_depth before the unchanged
 # mosaic/[-1,1] normalization. Invalid pixels are not episode rejections.
 return np.clip(np.nan_to_num(depth,nan=1.5,posinf=1.5,neginf=0.0),0.0,1.5)

def validate_action(env,action):
 if action.shape!=(14,) or not np.isfinite(action).all():raise ValueError('Invalid action shape/value')
 # RoboTwin's native Robot.set_gripper clips to [0,1]. Preserve that public
 # interface and record saturation; keep the raw predicted actions unchanged.
 report['native_gripper_saturation_commands']+=int(((action[[6,13]]<0)|(action[[6,13]]>1)).sum())
 joints=env.robot.left_arm_joints+env.robot.right_arm_joints
 values=np.r_[action[:6],action[7:13]]
 for joint,value in zip(joints,values):
  lim=np.asarray(joint.get_limits()).reshape(-1,2)[0]
  if not lim[0]<=value<=lim[1]:raise ValueError(f'Joint command outside limits: {joint.get_name()} {value} {lim.tolist()}')
try:
 save();accepted=None
 for attempt in range(a.max_expert_attempts):
  seed=a.seed+attempt;env=Task();random.seed(seed)
  try:
   set_stage('simulator_setup');env.setup_demo(now_ep_num=0,seed=seed,is_test=True,**args)
   set_stage('expert_precheck');info=env.play_once();ok=bool(env.plan_success and env.check_success())
   report['expert_attempts'].append({'seed':seed,'success':ok})
   if ok:accepted=(seed,info,env);break
  except UnStableError as error:
   report['expert_attempts'].append({'seed':seed,'success':False,'invalid_env':True,'error':str(error)})
  except IndexError as error:
   frames=traceback.extract_tb(error.__traceback__)
   if not reviewed_empty_grasp(a.task,stage,report['actions_executed'],getattr(env,'plan_success',None),error,frames):raise
   report['expert_attempts'].append({'seed':seed,'success':False,'invalid_env':True,'stage':'expert_precheck','error':repr(error),'plan_success':False,'review':f'empty grasp after failed expert plan at pinned put_bottles_dustbin.py:{frames[-1].lineno}','traceback':traceback.format_exc()})
  except AssertionError as error:
   if str(error) != 'target_pose cannot be None for move action.': raise
   report['expert_attempts'].append({'seed':seed,'success':False,'invalid_env':True,'stage':'expert_precheck','error':str(error)})
  finally:env.close_env();env=None
 if accepted is None:raise RuntimeError('Bounded expert precheck found no feasible episode')
 seed,info,env=accepted;random.seed(seed)
 report['task_object_lifecycle']='reuse_expert_instance_v2'
 set_stage('simulator_setup');env.setup_demo(now_ep_num=0,seed=seed,is_test=True,**args)
 set_stage('instruction_generation');descriptions=generate_episode_descriptions(a.task,[info['info']],1)
 instruction=str(np.random.choice(descriptions[0][report['instruction_split']]))
 actors=[]
 for actor in env.scene.get_all_actors():
  pose=actor.get_pose();actors.append({'name':actor.get_name(),'p':np.asarray(pose.p).tolist(),'q':np.asarray(pose.q).tolist()})
 actors.sort(key=lambda x:(x['name'],x['p']))
 report['scene_sha256']=hashlib.sha256(json.dumps(actors,sort_keys=True).encode()).hexdigest()
 report['task_config_sha256']=hashlib.sha256((root/'task_config'/f'{a.config}.yml').read_bytes()).hexdigest()
 report.update(seed=seed,instruction=instruction)
 env.set_instruction(instruction=instruction)
 report['native_step_limit']=int(env.step_lim)
 if a.prepare_only:
  obs=env.get_obs();g=obs['observation'];names=('head_camera','left_camera','right_camera')
  depth_m=gt_depth_m(g,names,report.setdefault('gt_depth_input_audit',{}))
  rgb=np.stack([g[c]['rgb'] for c in names]);ks=np.stack([g[c]['intrinsic_cv'] for c in names]);state=np.asarray(obs['joint_action']['vector'],dtype=np.float32)
  assert rgb.shape==(3,240,320,3) and rgb.dtype==np.uint8
  assert ks.shape==(3,3,3) and state.shape==(14,) and np.isfinite(ks).all() and np.isfinite(state).all()
  np.savez(out/'initial_observation.npz',rgb=rgb,intrinsics=ks,state=state,instruction=np.array(instruction),depth_m=depth_m)
  imageio.imwrite(out/'initial_rgb.png',rgb[0])
  report.update(status='ENVIRONMENT_PREFLIGHT_PASS',camera_order=list(names),rgb_shape=list(rgb.shape));save()
 else:
  set_stage('policy_rpc');client=Client(a.port);client.call('reset')
  writer=imageio.get_writer(str(out/'episode.mp4'),fps=10,codec='libx264',pixelformat='yuv420p',macro_block_size=1) if os.environ.get('FUSION_RECORD_VIDEO')=='1' else None
  step=0;pending=None;idx=0;started=time.perf_counter()
  while step<min(a.max_actions if a.max_actions is not None else env.step_lim,env.step_lim) and not env.eval_success:
   set_stage('simulator_observation');obs=env.get_obs();set_stage('observation_processing');g=obs['observation'];names=('head_camera','left_camera','right_camera')
   depth_m=gt_depth_m(g,names,report.setdefault('gt_depth_input_audit',{}))
   rgb=np.stack([g[c]['rgb'] for c in names]);ks=np.stack([g[c]['intrinsic_cv'] for c in names]);state=np.asarray(obs['joint_action']['vector'],dtype=np.float32)
   set_stage('video_write');writer.append_data(rgb[0]) if writer is not None else None;set_stage('policy_rpc');client.call('observe',rgb=rgb,intrinsics=ks,state=state,instruction=np.array(instruction),step=np.array(step),depth_m=depth_m)
   if pending is None or idx==24:
    result=client.call('predict',seed=np.array(seed+len(report['chunks'])))
    pending=result['actions'];idx=0
    if pending.shape!=(32,14):raise ValueError('Wrong action horizon')
    report['chunks'].append(json.loads(str(result['metric'])));save()
   set_stage('action_validation');validate_action(env,pending[idx]);set_stage('simulator_action');env.take_action(pending[idx],action_type='qpos')
   idx+=1;step+=1;report['actions_executed']=step
  report.update(status='EPISODE_COMPLETE' if env.eval_success or step>=env.step_lim else 'BOUNDED_EPISODE_TRUNCATED',success=bool(env.eval_success),elapsed_s=time.perf_counter()-started)
  save();client.call('finish')
except BaseException as e:
 report.update(status='FAILED',failure_stage=stage,error=repr(e),traceback=traceback.format_exc());save();raise
finally:
 if writer is not None:writer.close()
 if client is not None:client.close()
 if env is not None:env.close_env()
