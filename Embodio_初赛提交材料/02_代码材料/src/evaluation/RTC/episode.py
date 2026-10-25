"""One paired episode, retaining the official environment and success rule."""
import argparse
import importlib
import json
import os
from pathlib import Path
import random
import time
import traceback
import uuid

import numpy as np
import yaml

from RTC.recording import Recorder, request_from_obs, sha, write_json


class InvalidEnvironment(ValueError):
    """A verified seed no longer reconstructs its frozen scene."""


def scene(env):
    return dict(joints=env.get_obs()['joint_action']['vector'].tolist(), actors=[
        dict(name=a.name, pose=np.r_[a.get_pose().p, a.get_pose().q].tolist())
        for a in env.scene.get_all_actors()])


def same_scene(a, b):
    return (len(a['actors']) == len(b['actors']) and
            np.allclose(a['joints'], b['joints'], atol=1e-5, rtol=0) and
            all(x['name'] == y['name'] and np.allclose(x['pose'], y['pose'], atol=1e-5, rtol=0)
                for x, y in zip(a['actors'], b['actors'])))


def main(a):
    from deploy.websocket_client_policy import WebsocketClientPolicy
    jobpath = Path(a.job)
    job = json.loads(jobpath.read_text())
    root, output = Path(os.environ['ROBOTWIN_ROOT']), jobpath.parent
    result = dict(job, status='runtime_error', success=0, job_dir=str(output),
                  hostname=os.uname().nodename, inference_started=False)
    env = client = recorder = None
    started = time.monotonic()
    calls, executed_counts, inference_seconds, sample_seconds = 0, [], [], []
    targets, boundaries, ratios, pairs = [], [], [], []
    previous = feedback = None
    gripper_previous, gripper_switches = None, np.zeros(2, dtype=int)
    gripper_tv, gripper_outside = np.zeros(2), np.zeros(2, dtype=int)
    last_action = None
    nonfinite = False
    history = None
    previous_step = 0
    try:
        casepath = Path(job['case_path'])
        if sha(casepath) != job['case_sha256'] or sha(job['seed_manifest']) != job['seed_manifest_sha256']:
            raise ValueError('Frozen case/seed manifest changed')
        seeds = json.loads(Path(job['seed_manifest']).read_text())['seeds']
        if seeds[job['setting']][job['task']][job['episode_index']] != job['seed']:
            raise ValueError('Unpaired seed assignment')
        case = json.loads(casepath.read_text())
        if case['status'] != 'valid' or case.get('error'):
            raise ValueError('Case is not expert-valid')
        cfgname = {'clean': 'demo_clean', 'randomized': 'demo_randomized'}[job['setting']]
        cfg = yaml.safe_load((root/'env_cfg/task_config'/f'{cfgname}.yml').read_text())
        cfg.update(task_name=job['task'], task_config=cfgname, embodiment_name='aloha-agilex',
                   render_freq=0, save_data=False, collect_data=False, eval_video_log=False,
                   need_plan=True, eval_mode=True, save_path=str(output/'scratch'))
        robot = root/'assets/embodiments/aloha-agilex'
        rc = yaml.safe_load((robot/'config.yml').read_text())
        cfg.update(left_robot_file=str(robot), right_robot_file=str(robot), dual_arm_embodied=True,
                   left_embodiment_config=rc, right_embodiment_config=rc)
        env = getattr(importlib.import_module('envs.'+job['task']), job['task'])()
        random.seed(job['seed'])
        env.setup_demo(now_ep_num=job['seed'], seed=job['seed'], is_test=True, **cfg)
        initial = scene(env)
        if not same_scene(initial, case['initial_scene']):
            raise InvalidEnvironment('Paired scene mismatch')
        write_json(output/'initial_scene.json', initial)
        env.set_instruction(case['instruction'])
        client = WebsocketClientPolicy(host='127.0.0.1', port=a.port)
        sid = uuid.uuid4().hex
        def infer(obs):
            return client.infer(dict(obs, _eval_session=sid))
        meta = client.get_server_metadata()
        if (meta['model'], meta['H'], meta['flow_steps'], meta['precision'], meta['vision_attention']) != (
                job['checkpoint'], 50, 10, 'bf16', 'flash_attention_2'):
            raise ValueError('Server configuration mismatch')
        for key in ('beta', 'alpha', 'd'):
            if float(meta[key]) != float(job[key]):
                raise ValueError('Server guidance config mismatch')
        if job.get('history_protocol'):
            if not meta.get('history_protocol') or bool(meta['history_kind']) != job['has_history']:
                raise ValueError('History/control server mismatch')
            if meta.get('moe_backend') != 'original':
                raise ValueError('Changed MoE implementation')
            if job['has_history']:
                from History.target_memory import TargetEpisodeHistory
                history = TargetEpisodeHistory(kind=meta['history_kind'])
                history.reset(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState())
        infer(dict(reset=True, robo_name='robotwin', condition=job['condition'], policy_seed=0,
                   _eval_k=job['k']))
        recorder = Recorder(output/'artifacts', job.get('capture_rgb', False))
        recorder.capture(env, None)
        while env.take_action_cnt < env.step_lim and not env.eval_success:
            step = int(env.take_action_cnt)
            request = request_from_obs(env.get_obs(), case['instruction'])
            if job.get('history_protocol'):
                request.update(_executed_step=step, _executed_since_last=step-previous_step)
                if history is not None:
                    request.update(history.request())
            if feedback is not None:
                request['_feedback'] = feedback
            result['inference_started'] = True
            response = infer(request)
            if job.get('history_protocol'):
                expected_history = history is not None and history.eligible()
                if response['history_used'] != expected_history:
                    raise ValueError('Unexpected history bypass')
                if history is not None:
                    history.acknowledge(response['history_used'])
                previous_step = step
            actions = np.asarray(response['action'], dtype=np.float32)
            normalized = np.asarray(response['_normalized_actions'], dtype=np.float32)
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError('Nonfinite or malformed action block')
            # The exact array below is sent unchanged to env.take_action. Verify
            # the server cached that same high-level block, including the tail.
            digest = __import__('hashlib').sha256(np.ascontiguousarray(actions).tobytes()).hexdigest()
            if digest != response['_block']['sent_sha256']:
                raise ValueError('Dispatched target block differs from cache')
            recorder.inference(request, response, calls, step)
            if previous is not None and feedback['executed'] < 50:
                e = feedback['executed']
                active = list(range(12))+[28, 29]
                diff = normalized[:50-e, active]-previous[e:, active]
                boundaries.append(dict(call=calls, step=step, executed=e,
                    overlap_rmse=float(np.sqrt(np.mean(diff**2))),
                    boundary_rmse=float(np.sqrt(np.mean(diff[0]**2))),
                    adjacent_rmse=float(np.sqrt(np.mean((normalized[0, active]-previous[e-1, active])**2))),
                    physical_joint_delta=(actions[0, [*range(6), *range(7, 13)]]-
                        previous_physical[e, [*range(6), *range(7, 13)]]).tolist(),
                    physical_gripper_delta=(actions[0, [6, 13]]-previous_physical[e, [6, 13]]).tolist()))
                pairs.append(dict(first=calls-1, second=calls, executed=e))
            diagnostic = response['_diagnostics']
            inference_seconds.append(diagnostic['timing']['end_to_end_seconds'])
            sample_seconds.append(diagnostic['timing']['sample_seconds'])
            for row in diagnostic['steps']:
                ratios.append(row['ratio'])
                if any(n for counts in row['finite'].values() for n in counts.values()):
                    nonfinite = True
                    raise FloatingPointError('NaN/Inf in guidance audit')
            before = int(env.take_action_cnt)
            for action in actions[:job['k']]:
                if env.take_action_cnt >= env.step_lim or env.eval_success:
                    break
                grip = np.asarray(action)[[6, 13]]
                if gripper_previous is None:
                    gripper_previous = [None, None]
                for side, value in enumerate(grip):
                    state = 0 if value <= .2 else 1 if value >= .8 else gripper_previous[side]
                    if state is not None and gripper_previous[side] is not None:
                        gripper_switches[side] += state != gripper_previous[side]
                    gripper_previous[side] = state
                gripper_outside += (grip < 0) | (grip > 1)
                if last_action is not None:
                    gripper_tv += np.abs(grip-last_action[[6, 13]])
                last_action = np.array(action, copy=True)
                targets.append(np.asarray(action).tolist())
                env.take_action(action)
                if history is not None:
                    history.append(int(env.take_action_cnt),
                                   env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState())
                recorder.capture(env, action)
            executed = int(env.take_action_cnt)-before
            if not 0 < executed <= job['k']:
                raise ValueError('Invalid actual execution count')
            executed_counts.append(executed)
            feedback = dict(response['_block'], executed=executed)
            previous = normalized
            previous_physical = actions
            calls += 1
        result.update(status='valid', success=int(env.eval_success),
            paired_scene_verified=True, instruction=case['instruction'],
            episode_steps=int(env.take_action_cnt), step_limit=int(env.step_lim),
            metadata=meta, artifacts_manifest_sha256=recorder.finish())
        recorder = None
    except BaseException as exc:
        traceback.print_exc()
        nonfinite = nonfinite or 'Nonfinite' in str(exc) or 'NaN/Inf' in str(exc)
        # CUDA/import/hash/protocol failures remain runtime errors even before
        # the first inference. Do not relabel infrastructure failures as seeds
        # rejected by the official expert criterion.
        result.update(status='invalid_env' if isinstance(exc, InvalidEnvironment) else 'runtime_error',
                      error=repr(exc))
    finally:
        if recorder:
            try:
                recorder.close()
            except Exception:
                traceback.print_exc()
        if client:
            try:
                infer({'_close_session': True})
                client._ws.close()
            except Exception:
                traceback.print_exc()
        if env:
            try:
                env.close_env(clear_cache=True)
            except Exception:
                traceback.print_exc()
    write_json(output/'pairs.json', pairs)
    write_json(output/'boundaries.json', boundaries)
    result.update(num_inference_calls=calls, executed_counts=executed_counts,
        inference_seconds=inference_seconds, sample_seconds=sample_seconds,
        boundary_rmse=[x['boundary_rmse'] for x in boundaries],
        overlap_rmse=[x['overlap_rmse'] for x in boundaries],
        gripper_switches=gripper_switches.tolist(), guidance_ratios=ratios,
        gripper_total_variation=gripper_tv.tolist(), gripper_outside_count=gripper_outside.tolist(),
        nonfinite=nonfinite, wall_time_s=time.monotonic()-started)
    if history is not None:
        result.update(history.metrics())
    write_json(output/'result.json', result)
    print('EPISODE_RESULT', result['status'], result['success'], job['task'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--job', required=True)
    p.add_argument('--port', required=True, type=int)
    main(p.parse_args())
