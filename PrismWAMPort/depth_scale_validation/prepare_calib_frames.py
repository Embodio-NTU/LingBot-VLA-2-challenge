"""Render release-shaped frames for depth-scale calibration experiments.

Captures observations along the official expert trajectory so the wrist cameras
move by a known metric amount. Saved per camera: rgb, intrinsic_cv,
extrinsic_cv, cam2world_gl -- exactly the fields the official clean release
provides -- plus joint_action/endpose.

Ground-truth depth is saved alongside and is used ONLY to score accuracy. It is
never an input to depth construction or calibration; see calibrate_release.py,
which refuses to open the gt_depth_m arrays.
"""
# The parent guard catches Python exceptions and native crashes after startup.
import os as _guard_os, sys as _guard_sys
from rollout_review_guard import CHILD_FLAG, guarded_main
if __name__ == '__main__' and not _guard_os.environ.get(CHILD_FLAG):
 raise SystemExit(guarded_main(__file__, _guard_sys.argv[1:]))
import argparse, hashlib, importlib, json, os, random, sys, traceback
from pathlib import Path
import numpy as np, yaml
p = argparse.ArgumentParser()
p.add_argument('--robotwin', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--config', choices=['demo_clean', 'demo_randomized'], default='demo_clean')
p.add_argument('--seed', type=int, default=100001)
p.add_argument('--task', default='click_bell')
p.add_argument('--frames', type=int, default=12)
p.add_argument('--max-expert-attempts', type=int, default=3)
a = p.parse_args()
root = a.robotwin.resolve(); out = a.out.resolve(); out.mkdir(exist_ok=False, parents=True)
os.chdir(root); sys.path[:0] = [str(root), str(root / 'description/utils')]
args = yaml.safe_load((root / 'task_config' / f'{a.config}.yml').read_text())
args.update(task_name=a.task, task_config=a.config, ckpt_setting='calib_frames', policy_name='calib',
            eval_mode=True, render_freq=0, save_data=False, eval_video_save_dir=None)
args['data_type'].update(rgb=True, qpos=True, depth=True, endpose=True, pointcloud=False,
                         mesh_segmentation=False, actor_segmentation=False)
embodiments = yaml.safe_load((root / 'task_config/_embodiment_config.yml').read_text())
assert args['embodiment'] == ['aloha-agilex']
robot_path = Path(embodiments['aloha-agilex']['file_path'])
robot_path = root / robot_path if not robot_path.is_absolute() else robot_path
args.update(left_robot_file=str(robot_path), right_robot_file=str(robot_path), dual_arm_embodied=True)
args['left_embodiment_config'] = yaml.safe_load((robot_path / 'config.yml').read_text())
args['right_embodiment_config'] = args['left_embodiment_config']
cameras = yaml.safe_load((root / 'task_config/_camera_config.yml').read_text())
cam = cameras[args['camera']['head_camera_type']]
args.update(head_camera_h=cam['h'], head_camera_w=cam['w'])
if not a.task.replace('_', '').isalnum() or not (root / 'envs' / f'{a.task}.py').is_file():
 raise ValueError('Unknown task')
Task = getattr(importlib.import_module(f'envs.{a.task}'), a.task)
from envs.utils.create_actor import UnStableError

report = {'status': 'RUNNING', 'task': a.task, 'configuration': a.config,
          'scope': 'release-shaped calibration frames; GT depth stored for scoring only',
          'camera_type': args['camera']['head_camera_type'], 'expert_attempts': [], 'frames': 0}
env = None; stage = 'initialization'


def save():
 tmp = out / 'render.tmp'; tmp.write_text(json.dumps(report, indent=2)); tmp.replace(out / 'render.json')


def capture(env):
 """Release-shaped fields plus GT depth (scoring only)."""
 obs = env.get_obs(); g = obs['observation']; frame = {}
 for name, view in g.items():
  if 'rgb' not in view or 'intrinsic_cv' not in view:
   continue
  rgb = np.asarray(view['rgb'])
  if rgb.ndim != 3 or rgb.shape[2] != 3:
   raise ValueError(f'Unexpected rgb shape for {name}: {rgb.shape}')
  frame[f'{name}/rgb'] = rgb.astype(np.uint8)
  for key in ('intrinsic_cv', 'extrinsic_cv', 'cam2world_gl'):
   frame[f'{name}/{key}'] = np.asarray(view[key], dtype=np.float64)
  # Native RoboTwin aligned depth is millimetres; same conversion the GT eval uses.
  frame[f'{name}/gt_depth_m'] = (np.asarray(view['depth']).astype(np.float32) / 1000.0)
 frame['joint_action/vector'] = np.asarray(obs['joint_action']['vector'], dtype=np.float64)
 for key, value in obs.get('endpose', {}).items():
  frame[f'endpose/{key}'] = np.asarray(value, dtype=np.float64)
 return frame


try:
 save(); accepted = None
 for attempt in range(a.max_expert_attempts):
  seed = a.seed + attempt; env = Task(); random.seed(seed)
  try:
   stage = 'simulator_setup'; env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
   stage = 'expert_precheck'; info = env.play_once(); ok = bool(env.plan_success and env.check_success())
   report['expert_attempts'].append({'seed': seed, 'success': ok})
   if ok:
    accepted = seed; break
  except UnStableError as error:
   report['expert_attempts'].append({'seed': seed, 'success': False, 'invalid_env': True, 'error': str(error)})
  except AssertionError as error:
   if str(error) != 'target_pose cannot be None for move action.':
    raise
   report['expert_attempts'].append({'seed': seed, 'success': False, 'invalid_env': True, 'error': str(error)})
  finally:
   env.close_env(); env = None
 if accepted is None:
  raise RuntimeError('Bounded expert precheck found no feasible episode')
 seed = accepted; env = Task(); random.seed(seed)
 stage = 'simulator_setup'; env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
 report['seed'] = seed
 report['task_config_sha256'] = hashlib.sha256((root / 'task_config' / f'{a.config}.yml').read_bytes()).hexdigest()

 stage = 'capture'
 captured = [capture(env)]
 original = env.take_dense_action

 def hooked(control_seq, save_freq=-1):
  result = original(control_seq, save_freq=save_freq)
  if len(captured) < a.frames:
   captured.append(capture(env))
  return result

 env.take_dense_action = hooked
 env.play_once()
 report['expert_replay_success'] = bool(env.plan_success and env.check_success())

 stage = 'write'
 payload = {f'f{i}/{k}': v for i, frame in enumerate(captured) for k, v in frame.items()}
 np.savez_compressed(out / 'calib_frames.npz', **payload)
 names = sorted({k.split('/')[0] for k in captured[0] if '/' in k and k.split('/')[0] not in ('joint_action', 'endpose')})
 positions = {}
 for name in names:
  # cam2world_gl translation is the camera centre in world metres.
  positions[name] = [np.asarray(frame[f'{name}/cam2world_gl'])[:3, 3].tolist() for frame in captured]
 report.update(status='CALIB_FRAMES_READY', frames=len(captured), cameras=names,
               camera_world_positions=positions,
               rgb_shape=list(np.asarray(captured[0][f'{names[0]}/rgb']).shape),
               motion_m={name: float(np.linalg.norm(np.asarray(positions[name][-1]) - np.asarray(positions[name][0])))
                         for name in names})
 save()
except BaseException as e:
 report.update(status='FAILED', failure_stage=stage, error=repr(e), traceback=traceback.format_exc()); save(); raise
finally:
 if env is not None:
  env.close_env()
