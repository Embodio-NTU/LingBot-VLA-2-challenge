"""One direct policy episode, no expert collection or feasibility filtering.

An explicit instruction is required because legacy instruction generation calls
the expert. No retries, seed substitution, scene rejection, or success chasing.
The parent preserves native simulator crashes separately from policy failures.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import traceback


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robotwin', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--config', choices=('demo_clean', 'demo_randomized'), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--scene-id', required=True, help='Operator-defined scene label; official scope remains unresolved')
    p.add_argument('--instruction', required=True, help='Supplied task instruction; never generated via expert')
    p.add_argument('--depth-mode', choices=('gt', 'predicted-calibrated'), required=True)
    p.add_argument('--port', type=int, default=18716)
    p.add_argument('--max-actions', type=int, default=None)
    p.add_argument('--execute-chunk', type=int, default=24)
    p.add_argument('--_child', action='store_true', help=argparse.SUPPRESS)
    return p


def save(path, value):
    tmp = path.with_suffix('.pending.json')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def classify(stage):
    if stage.startswith('policy_') or stage == 'action_validation':
        return 'policy_errors'
    return 'infrastructure_errors'


def gt_depth(views, names, audit):
    import numpy as np
    depth = np.stack([views[name]['depth'] for name in names]).astype(np.float32) / 1000.
    if depth.shape != (3, 240, 320):
        raise ValueError('Expected aligned camera depth [3,240,320] in RoboTwin millimeters')
    audit['frames'] += 1
    audit['nonfinite_pixels'] += int((~np.isfinite(depth)).sum())
    audit['out_of_range_pixels'] += int(((depth < 0) | (depth > 1.5)).sum())
    return np.clip(np.nan_to_num(depth, nan=1.5, posinf=1.5, neginf=0.), 0., 1.5)


def child(a):
    import numpy as np
    import yaml
    from eval_rpc import Client
    out, root = a.out.absolute(), a.robotwin.resolve()
    report = dict(status='STARTED', task=a.task, configuration=a.config, seed=a.seed,
                  scene_id=a.scene_id, scene_scope='operator_supplied_not_officially_clarified',
                  instruction=a.instruction, instruction_source='explicit_cli_no_expert', depth_mode=a.depth_mode,
                  expert_attempts=0, expert_collection_limit_per_defined_scene=5,
                  expert_collection_enabled=False, policy_episodes=0, actions_executed=0,
                  policy_errors=[], infrastructure_errors=[], chunks=[],
                  gt_depth_audit=dict(frames=0, nonfinite_pixels=0, out_of_range_pixels=0))
    stage = 'initialization'
    def set_stage(value):
        nonlocal stage
        stage = value
        report['stage'] = stage
        save(out / 'episode.json', report)
    env = client = None
    try:
        os.chdir(root)
        sys.path[:0] = [str(root)]
        commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != '13c3c47ff4312dd62484bcd51be034af55c062d1':
            raise ValueError('Unexpected RoboTwin source commit')
        report['robotwin_commit'] = commit
        if not a.task.replace('_', '').isalnum() or not (root / 'envs' / (a.task + '.py')).is_file():
            raise ValueError('Unknown task')
        args = yaml.safe_load((root / 'task_config' / (a.config + '.yml')).read_text())
        args.update(task_name=a.task, task_config=a.config, ckpt_setting='full_checkpoint', policy_name='full',
                    eval_mode=True, render_freq=0, save_data=False, eval_video_save_dir=None)
        args['data_type'].update(rgb=True, qpos=True, depth=True, pointcloud=False,
                                 mesh_segmentation=False, actor_segmentation=False)
        embodiments = yaml.safe_load((root / 'task_config/_embodiment_config.yml').read_text())
        if args['embodiment'] != ['aloha-agilex']:
            raise ValueError('Unexpected embodiment')
        robot = Path(embodiments['aloha-agilex']['file_path'])
        robot = root / robot if not robot.is_absolute() else robot
        config = yaml.safe_load((robot / 'config.yml').read_text())
        args.update(left_robot_file=str(robot), right_robot_file=str(robot), dual_arm_embodied=True,
                    left_embodiment_config=config, right_embodiment_config=config)
        cameras = yaml.safe_load((root / 'task_config/_camera_config.yml').read_text())
        camera = cameras[args['camera']['head_camera_type']]
        args.update(head_camera_h=camera['h'], head_camera_w=camera['w'])
        Task = getattr(importlib.import_module('envs.' + a.task), a.task)
        env = Task()
        def expert_forbidden(*args, **kwargs):
            raise RuntimeError('Expert collection is disabled; no attempt may be initiated')
        env.play_once = expert_forbidden
        random.seed(a.seed)
        np.random.seed(a.seed)
        # Record initiation before setup so even a native crash preserves the
        # attempted policy denominator. No seed is silently discarded.
        report['policy_episodes'] = 1
        set_stage('simulator_setup')
        env.setup_demo(now_ep_num=0, seed=a.seed, is_test=True, **args)
        env.set_instruction(instruction=a.instruction)
        report['native_step_limit'] = int(env.step_lim)
        set_stage('policy_connection')
        client = Client(a.port)
        set_stage('policy_reset')
        client.call('reset')
        step, pending, index = 0, None, 0
        limit = min(env.step_lim, a.max_actions if a.max_actions is not None else env.step_lim)
        while step < limit and not env.eval_success:
            set_stage('simulator_observation')
            obs = env.get_obs()
            names = ('head_camera', 'left_camera', 'right_camera')
            views = obs['observation']
            rgb = np.stack([views[c]['rgb'] for c in names])
            k = np.stack([views[c]['intrinsic_cv'] for c in names])
            state = np.asarray(obs['joint_action']['vector'], dtype=np.float32)
            depth = gt_depth(views, names, report['gt_depth_audit'])
            if step == 0:
                h = hashlib.sha256()
                for value in (rgb, k, state, depth):
                    h.update(np.ascontiguousarray(value).tobytes())
                report['initial_observation_sha256'] = h.hexdigest()
                np.savez(out / 'initial_observation.npz', rgb=rgb, intrinsics=k, state=state, depth_m=depth)
            set_stage('policy_observe')
            client.call('observe', rgb=rgb, intrinsics=k, state=state, instruction=np.array(a.instruction),
                        step=np.array(step), depth_m=depth)
            if pending is None or index == a.execute_chunk:
                set_stage('policy_predict')
                result = client.call('predict', seed=np.array(a.seed + len(report['chunks'])))
                pending, index = result['actions'], 0
                if pending.shape != (32, 14) or not np.isfinite(pending).all():
                    raise ValueError('Invalid predicted action chunk')
                report['chunks'].append(json.loads(str(result['metric'])))
            set_stage('action_validation')
            action = pending[index]
            joints = env.robot.left_arm_joints + env.robot.right_arm_joints
            for joint, value in zip(joints, np.r_[action[:6], action[7:13]]):
                bounds = np.asarray(joint.get_limits()).reshape(-1, 2)[0]
                if not bounds[0] <= value <= bounds[1]:
                    raise ValueError('Predicted joint outside native limits: ' + joint.get_name())
            report['native_gripper_saturations'] = report.get('native_gripper_saturations', 0) + int(
                ((action[[6, 13]] < 0) | (action[[6, 13]] > 1)).sum())
            set_stage('simulator_action')
            env.take_action(action, action_type='qpos')
            step += 1
            index += 1
            report['actions_executed'] = step
        report.update(success=bool(env.eval_success), status='EPISODE_COMPLETE' if env.eval_success or step >= env.step_lim
                      else 'BOUNDED_EPISODE_TRUNCATED')
        set_stage('policy_finish')
        client.call('finish')
    except BaseException as error:
        # Transport failures have unknown policy outcome, and are not mislabeled
        # as a model exception or a successful policy retry.
        category = 'infrastructure_errors' if isinstance(error, (OSError, EOFError)) else classify(stage)
        report[category].append(dict(stage=stage, error=repr(error), traceback=traceback.format_exc()))
        report['status'] = 'STOPPED_NO_RETRY'
        raise
    finally:
        save(out / 'episode.json', report)
        if client is not None:
            client.close()
        if env is not None:
            env.close_env()


def main():
    p = parser()
    a = p.parse_args()
    if a.depth_mode != 'gt':
        p.error('Calibrated predicted depth blocked pending camera-pose integration')
    if not a.instruction.strip() or not a.scene_id.strip() or not 1 <= a.execute_chunk <= 32:
        p.error('Nonempty instruction/scene-id and chunk in [1,32] required')
    if a.max_actions is not None and a.max_actions < 1:
        p.error('max-actions must be positive')
    a.out = a.out.absolute()
    if a._child:
        child(a)
        return
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / 'process.log').open('x') as log:
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], '--_child'],
                                stdout=log, stderr=subprocess.STDOUT)
    path = a.out / 'episode.json'
    report = json.loads(path.read_text()) if path.exists() else dict(expert_attempts=0, policy_episodes=0,
                                                policy_errors=[], infrastructure_errors=[], stage='initialization')
    report['process_returncode'] = result.returncode
    if result.returncode and not (report['policy_errors'] or report['infrastructure_errors']):
        report['infrastructure_errors'].append(dict(stage=report['stage'], returncode=result.returncode,
                                                   error='native crash or process failure; policy outcome unresolved'))
        report['status'] = 'INFRASTRUCTURE_FAILURE_NO_RETRY'
    save(path, report)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if result.returncode == 0 else 1)


if __name__ == '__main__':
    main()
