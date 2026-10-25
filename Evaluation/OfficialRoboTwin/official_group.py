"""Run one task/setting until 100 expert-valid policy episodes are recorded.

The simulator's official evaluator skips unstable expert scenes and counts the
next valid scene. This worker preserves that rule while using the reviewed RTC
server in combined mode.
"""
import argparse
import hashlib
import importlib
import json
import os
import random
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import yaml

from RTC.recording import request_from_obs
from deploy.websocket_client_policy import WebsocketClientPolicy


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


class Client(WebsocketClientPolicy):
    def __init__(self, *args, **kwargs):
        self.session = uuid.uuid4().hex
        super().__init__(*args, **kwargs)

    def infer(self, obs):
        return super().infer(dict(obs, _eval_session=self.session))


def scene(env):
    return dict(joints=env.get_obs()['joint_action']['vector'].tolist(), actors=[
        dict(name=a.name, pose=np.r_[a.get_pose().p, a.get_pose().q].tolist())
        for a in env.scene.get_all_actors()])


def setup_config(root, task, setting, output):
    cfgname = {'clean': 'demo_clean', 'randomized': 'demo_randomized'}[setting]
    cfg = yaml.safe_load((root / 'env_cfg/task_config' / f'{cfgname}.yml').read_text())
    short_scratch = Path('/tmp') / ('rw' + hashlib.blake2s(
        str(output).encode(), digest_size=6
    ).hexdigest())
    short_scratch.mkdir(parents=True, exist_ok=True)
    cfg.update(task_name=task, task_config=cfgname, embodiment_name='aloha-agilex',
               render_freq=0, save_data=False, collect_data=False, eval_video_log=False,
               need_plan=True, eval_mode=True, save_path=str(short_scratch))
    robot = root / 'assets/embodiments/aloha-agilex'
    rc = yaml.safe_load((robot / 'config.yml').read_text())
    cfg.update(left_robot_file=str(robot), right_robot_file=str(robot),
               dual_arm_embodied=True, left_embodiment_config=rc,
               right_embodiment_config=rc)
    return cfg, cfgname


def expert_case(env, cfg, task, seed, instruction_fn):
    random.seed(seed)
    env.setup_demo(now_ep_num=seed, seed=seed, is_test=True, **cfg)
    info = env.play_once()
    env.close_env()
    plan = bool(env.plan_success)
    check = bool(env.check_success()) if plan else False
    if not (plan and check):
        return None
    instruction = task
    try:
        choices = instruction_fn(task, [info.get('info', {})], 10, seed=seed)[0].get(cfg['eval_instruction'])
        if choices:
            instruction = random.Random(f'{seed}:select').choice(choices)
    except Exception:
        traceback.print_exc()
    random.seed(seed)
    env.setup_demo(now_ep_num=seed, seed=seed, is_test=True, **cfg)
    initial = scene(env)
    return dict(seed=seed, instruction=instruction, initial_scene=initial,
                expert_info=info, expert_plan_success=plan, expert_check_success=check)


def policy_episode(env, cfg, case, client, job, output):
    env.set_instruction(case['instruction'])
    sid = client.session
    client.infer(dict(reset=True, robo_name='robotwin', condition='combined',
                       policy_seed=0, _eval_k=35))
    calls, previous, feedback = 0, None, None
    # The server validates the number of actions executed since the previous
    # inference request. Keep the step at which the previous request started;
    # storing the post-execution step would make the next delta zero.
    previous_request_step = 0
    started = time.monotonic()
    while env.take_action_cnt < env.step_lim and not env.eval_success:
        step = int(env.take_action_cnt)
        request = request_from_obs(env.get_obs(), case['instruction'])
        request.update(_executed_step=step, _executed_since_last=step - previous_request_step)
        if feedback is not None:
            request['_feedback'] = feedback
        response = client.infer(request)
        actions = np.asarray(response['action'], dtype=np.float32)
        if actions.shape != (50, 14) or not np.isfinite(actions).all():
            raise FloatingPointError('nonfinite or malformed action block')
        if previous is not None and feedback is not None and feedback.get('executed', 0) < 50:
            pass
        before = int(env.take_action_cnt)
        for action in actions[:35]:
            if env.take_action_cnt >= env.step_lim or env.eval_success:
                break
            env.take_action(action)
        executed = int(env.take_action_cnt) - before
        if not 0 < executed <= 35:
            raise ValueError('invalid actual execution count')
        feedback = dict(response['_block'], executed=executed)
        previous_request_step = step
        previous = actions
        calls += 1
    return dict(status='valid', success=int(env.eval_success), task=job['task'],
                setting=job['setting'], seed=case['seed'], episode_index=job['episode_index'],
                condition='combined', k=35, beta=10.0, alpha=1.0, d=0,
                checkpoint=job['checkpoint'], policy_seed=0, H=50, flow_steps=10,
                precision=job['precision'], vision_attention=job['vision_attention'],
                expert_success=True, paired_scene_verified=False,
                instruction=case['instruction'], episode_steps=int(env.take_action_cnt),
                step_limit=int(env.step_lim), num_inference_calls=calls,
                wall_time_s=time.monotonic() - started, job_dir=str(output))


def main(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ['ROBOTWIN_ROOT'])
    import sys
    sys.path.insert(0, str(root / 'description/utils'))
    task, setting = args.task, args.setting
    checkpoint = os.environ.get('RTC_CHECKPOINT', 'paired_control_16000')
    checkpoint_label = os.environ.get('RTC_CHECKPOINT_LABEL', checkpoint)
    cfg, cfgname = setup_config(root, task, setting, out)
    from generate_episode_instructions import generate_episode_descriptions
    env_class = getattr(importlib.import_module('envs.' + task), task)
    env = env_class()
    client = None
    skip = set(args.skip_seed)
    results = []
    invalid = 0
    candidate = args.seed_start
    started = time.time()
    try:
        client = Client(host='127.0.0.1', port=args.port)
        meta = client.get_server_metadata()
        expected = (checkpoint, 50, 10, 'bf16', 'flash_attention_2')
        actual = (meta.get('model'), meta.get('H'), meta.get('flow_steps'),
                  meta.get('precision'), meta.get('vision_attention'))
        if actual != expected or meta.get('default_condition') != 'combined':
            raise ValueError(f'server metadata mismatch: {actual}, {meta}')
        while len(results) < args.target:
            if args.seed_end is not None and candidate >= args.seed_end:
                raise RuntimeError(f'only {len(results)} valid episodes in seed range [{args.seed_start}, {args.seed_end})')
            if args.seed_end is None and candidate > args.max_seed:
                raise RuntimeError(f'only {len(results)} valid episodes by seed {candidate}')
            seed = candidate
            candidate += 1
            if seed in skip:
                continue
            try:
                case = expert_case(env, cfg, task, seed, generate_episode_descriptions)
            except Exception as exc:
                invalid += 1
                write(out / 'screening' / f'{seed:05d}.json', dict(status='invalid_env', seed=seed, error=repr(exc)))
                try:
                    env.close_env(clear_cache=True)
                except Exception:
                    pass
                continue
            if case is None:
                invalid += 1
                write(out / 'screening' / f'{seed:05d}.json', dict(status='invalid_env', seed=seed, expert_success=False))
                continue
            job = dict(task=task, setting=setting, episode_index=args.episode_offset + len(results),
                       checkpoint=checkpoint_label, precision=meta['precision'],
                       vision_attention=meta['vision_attention'])
            try:
                result = policy_episode(env, cfg, case, client, job, out / f'{len(results):05d}')
                result.update(expert_seed=seed, candidate_seed=seed, screen_invalid_before=invalid,
                              server_metadata=meta)
                results.append(result)
                write(out / f'{len(results)-1:05d}.json', result)
                write(out / 'progress.json', dict(task=task, setting=setting, valid=len(results),
                                                  target=args.target, candidates=candidate, invalid=invalid,
                                                  updated=time.time()))
            except Exception as exc:
                write(out / 'runtime-errors' / f'{seed:05d}.json', dict(status='runtime_error', seed=seed, error=repr(exc)))
            finally:
                try:
                    env.close_env(clear_cache=True)
                except Exception:
                    pass
                env = env_class()
        write(out / 'complete.json', dict(status='complete', task=task, setting=setting,
                                          valid=len(results), target=args.target, candidates=candidate,
                                          invalid=invalid, runtime_errors=len(list((out/'runtime-errors').glob('*.json'))),
                                          seconds=time.time()-started))
    except BaseException as exc:
        write(out / 'failed.json', dict(status='failed', task=task, setting=setting, valid=len(results),
                                       target=args.target, candidates=candidate, invalid=invalid, error=repr(exc),
                                       traceback=traceback.format_exc()))
        raise
    finally:
        if client:
            try:
                client.infer({'_close_session': True})
                client._ws.close()
            except Exception:
                pass
        try:
            env.close_env(clear_cache=True)
        except Exception:
            pass


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True)
    p.add_argument('--setting', choices=['clean', 'randomized'], required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--port', required=True, type=int)
    p.add_argument('--episode-offset', type=int, default=10)
    p.add_argument('--target', type=int, default=90)
    p.add_argument('--max-seed', type=int, default=2000)
    p.add_argument('--seed-start', type=int, default=0)
    p.add_argument('--seed-end', type=int, default=None, help='exclusive candidate seed bound for disjoint shards')
    p.add_argument('--skip-seed', type=int, action='append', default=[])
    main(p.parse_args())
