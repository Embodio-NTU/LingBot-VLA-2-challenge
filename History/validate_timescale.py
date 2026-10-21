#!/usr/bin/env python3
"""Collect one validation-only clean expert demo and replay through take_action.

Run in a fresh directory. No executor edits, interpolation, or cache removal.
External wrappers only observe the entry/exit indices of collection segments.
"""
import argparse
import hashlib
import importlib
import json
import os
import pickle
from pathlib import Path
import random
import sys
import time
import traceback
import types
import numpy as np
import h5py
import yaml


def write(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False,
                  default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x))


def poses(env):
    return np.asarray([env.get_arm_pose('left'), env.get_arm_pose('right')])


def scene(env):
    return dict(poses=poses(env), joints=env.get_obs()['joint_action']['vector'],
                actors=[dict(name=a.name, pose=np.r_[a.get_pose().p, a.get_pose().q])
                        for a in env.scene.get_all_actors()])


def same_scene(a, b):
    return (np.allclose(a['poses'], b['poses'], rtol=0, atol=1e-5)
            and np.allclose(a['joints'], b['joints'], rtol=0, atol=1e-5)
            and len(a['actors']) == len(b['actors'])
            and all(x['name'] == y['name'] and np.allclose(x['pose'], y['pose'], rtol=0, atol=1e-5)
                    for x, y in zip(a['actors'], b['actors'])))


def run(a):
    out = Path(a.output).resolve(); out.mkdir(exist_ok=False)
    root = Path(a.simulator).resolve()
    os.chdir(root); sys.path.insert(0, str(root))
    sys.path.insert(0, str(root/'envs/curobo/src'))
    sys.path.insert(0, str(root/'XPolicyLab'))
    cfg = yaml.safe_load((root/'env_cfg/task_config/demo_clean.yml').read_text())
    robot = root/'assets/embodiments/aloha-agilex'
    rc = yaml.safe_load((robot/'config.yml').read_text())
    cfg.update(task_name=a.task, task_config='demo_clean', embodiment_name='aloha-agilex',
               render_freq=0, save_data=False, collect_data=False, eval_video_log=False,
               need_plan=True, eval_mode=False, save_path=str(out/'expert'),
               left_robot_file=str(robot), right_robot_file=str(robot), dual_arm_embodied=True,
               left_embodiment_config=rc, right_embodiment_config=rc)
    sources = ['envs/_base_task.py', 'envs/robot/robot.py', 'envs/robot/planner.py',
               f'envs/{a.task}.py', 'env_cfg/task_config/demo_clean.yml',
               'assets/embodiments/aloha-agilex/config.yml']
    write(out/'provenance.json', dict(task=a.task, seed=a.seed, validation_only=True,
         training_allowed=False, simulator=str(root), source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}, config=cfg))
    env = getattr(importlib.import_module('envs.'+a.task), a.task)()
    start = time.time(); stage = 'planning'; segments = []
    def setup():
        random.seed(a.seed)
        env.setup_demo(now_ep_num=0, seed=a.seed, **cfg)
    try:
        if a.collected:
            collected = Path(a.collected).resolve()
            initial_collect = json.loads((collected/'collection.json').read_text())['initial']
            segments = json.loads((collected/'segments.json').read_text())
        else:
            setup(); initial_plan = scene(env)
            info = env.play_once()
            valid = bool(env.plan_success and env.check_success())
            write(out/'plan.json', dict(valid=valid, plan_success=env.plan_success, info=info, initial=initial_plan))
            if not valid:
                write(out/'result.json', dict(status='invalid_expert', seed=a.seed, task=a.task)); return
            env.save_traj_data(0); env.close_env()
            stage = 'collection'
            cfg.update(need_plan=False, save_data=True)
            setup(); initial_collect = scene(env)
            traj = env.load_tran_data(0)
            cfg.update(left_joint_path=traj['left_joint_path'], right_joint_path=traj['right_joint_path'])
            env.set_path_lst(cfg)
            # Observe dense-action boundaries without changing control/recording calls.
            # This does not cover the separate simultaneous dual-arm path.
            original = env.take_dense_action
            def observe(this, *args, **kwargs):
                first = int(this.FRAME_IDX); before = poses(this)
                result = original(*args, **kwargs)
                segments.append(dict(first=first, stop=int(this.FRAME_IDX), before=before, after=poses(this)))
                return result
            env.take_dense_action = types.MethodType(observe, env)
            info = env.play_once()
            write(out/'segments.json', segments)
            write(out/'collection.json', dict(initial=initial_collect, same_as_plan=same_scene(initial_plan, initial_collect),
                  success=bool(env.check_success()), frames=env.FRAME_IDX, info=info))
            env.close_env(); env.merge_pkl_to_hdf5_video(instructions=[a.task.replace('_', ' ')])
            env.take_dense_action = original
            collected = out
        cache = collected/'expert/.cache/episode0'
        files = sorted(cache.glob('*.pkl'), key=lambda p: int(p.stem))
        if [int(p.stem) for p in files] != list(range(len(files))):
            raise ValueError('Noncontiguous collection frame indices')
        recorded, commands = [], []
        for path in files:
            with path.open('rb') as f: row = pickle.load(f)
            recorded.append([row['endpose']['left_endpose'], row['endpose']['right_endpose']])
            commands.append(row['joint_action']['vector'])
        recorded, commands = np.asarray(recorded), np.asarray(commands)
        # Pose-only raw-schema view of exact collector frames, no resampling.
        h5path = out/'validation_raw.hdf5'
        with h5py.File(h5path, 'x') as f:
            f.create_dataset('endpose/left_endpose', data=recorded[:, 0])
            f.create_dataset('endpose/right_endpose', data=recorded[:, 1])
            f.create_dataset('joint_action/vector', data=commands)
            f.attrs['validation_only'] = True
            f.attrs['source_cache'] = str(cache)
        if a.collected: write(out/'segments.json', segments)
        stage = 'replay'
        cfg.update(need_plan=True, save_data=False, eval_mode=True)
        cfg.pop('left_joint_path', None); cfg.pop('right_joint_path', None)
        setup(); initial_online = scene(env)
        equal = same_scene(initial_collect, initial_online)
        write(out/'replay_scene.json', dict(initial=initial_online, exact_scene=equal))
        online = [poses(env)]; trace = []
        # raw row0 is initial state; action[t] targets raw row t+1.
        for t, command in enumerate(commands[1:]):
            if env.eval_success or env.take_action_cnt >= env.step_lim: break
            before = int(env.take_action_cnt)
            env.take_action(command)
            actual = poses(env); online.append(actual)
            trace.append(dict(t_before=t, t_after=t+1, raw_target_index=t+1,
                              counter_before=before, counter_after=int(env.take_action_cnt),
                              interrupted_by_success=bool(env.eval_success)))
            if int(env.take_action_cnt) != before+1:
                raise AssertionError('One target row did not advance outer counter exactly once')
        write(out/'trace.json', trace)
        online = np.asarray(online)
        # Exclude last target if success interrupted it mid-controller.
        complete = len(online) - int(bool(env.eval_success))
        reference = recorded[:complete]; observed = online[:complete]
        position = np.linalg.norm(reference[..., :3]-observed[..., :3], axis=-1)
        q1 = reference[..., 3:] / np.linalg.norm(reference[..., 3:], axis=-1, keepdims=True)
        q2 = observed[..., 3:] / np.linalg.norm(observed[..., 3:], axis=-1, keepdims=True)
        angle = np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(q1*q2, axis=-1)), 0, 1)))
        with (out/'replay_arrays.npz').open('xb') as f:
            np.savez_compressed(f, recorded=recorded, online=online, commands=commands,
                                position_error=position, rotation_error_deg=angle)
        per_arm = {}
        alarms = []
        for arm, name in enumerate(('left', 'right')):
            pe = np.quantile(position[:, arm], [.5, .9, .99]); re = np.quantile(angle[:, arm], [.5, .9, .99])
            per_arm[name] = dict(position_error_m=pe, rotation_error_deg=re)
            if pe[1]>.005 or pe[2]>.010 or re[1]>2 or re[2]>5: alarms.append(name+'_pose_mismatch')
            refdelta = np.linalg.norm(np.diff(reference[:, arm, :3], axis=0), axis=-1)
            obsdelta = np.linalg.norm(np.diff(observed[:, arm, :3], axis=0), axis=-1)
            refq = np.quantile(refdelta, [.5, .9, .99]); obsq = np.quantile(obsdelta, [.5, .9, .99])
            per_arm[name].update(reference_delta_m=refq, online_delta_m=obsq)
            if (np.abs(refq-obsq) > np.maximum(.001, .2*refq)).any(): alarms.append(name+'_step_scale_mismatch')
            if complete > 30:
                path_ref = np.convolve(refdelta, np.ones(30), 'valid')
                path_obs = np.convolve(obsdelta, np.ones(30), 'valid')
                net_ref = np.linalg.norm(reference[30:, arm, :3]-reference[:-30, arm, :3], axis=-1)
                net_obs = np.linalg.norm(observed[30:, arm, :3]-observed[:-30, arm, :3], axis=-1)
                for label, x, y in [('path30', path_ref, path_obs), ('net30', net_ref, net_obs)]:
                    qx, qy = np.quantile(x, [.5, .9, .99]), np.quantile(y, [.5, .9, .99])
                    per_arm[name][label] = dict(reference=qx, online=qy)
                    if (np.abs(qx-qy) > np.maximum(.005, .2*qx)).any(): alarms.append(name+'_'+label+'_scale_mismatch')
        # Identify bell downward collection segments from measured start/end z.
        descent_stop = None
        if a.task == 'click_bell':
            downward = [s['stop'] for s in segments if np.min(np.asarray(s['after'])[:, 2]-np.asarray(s['before'])[:, 2]) < -.02]
            if downward: descent_stop = downward[-1]
            if descent_stop is None or complete < descent_stop: alarms.append('bell_descent_censored')
        if complete-1 < 40: alarms.append('prefix_less_than_40_actions')
        if not equal: alarms.append('scene_not_exact')
        write(out/'result.json', dict(status='investigate' if alarms else 'candidate_pass', task=a.task, seed=a.seed,
             source_frames=len(recorded), replay_frames=len(online), complete_prefix_frames=complete,
             complete_actions=complete-1, success=bool(env.eval_success), descent_stop=descent_stop,
             exact_scene=equal, alarms=alarms, per_arm=per_arm, seconds=time.time()-start,
             hdf5_sha256=hashlib.sha256(h5path.read_bytes()).hexdigest()))
    except BaseException as e:
        traceback.print_exc()
        if not (out/'result.json').exists():
            write(out/'result.json', dict(status='runtime_error', stage=stage, error=repr(e), seconds=time.time()-start))
        raise
    finally:
        try: env.close_env(clear_cache=True)
        except Exception: pass


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--simulator', required=True); p.add_argument('--output', required=True)
    p.add_argument('--task', choices=['click_bell', 'lift_pot', 'move_can_pot'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--collected', help='Reuse retained validation collection cache read-only')
    run(p.parse_args())
