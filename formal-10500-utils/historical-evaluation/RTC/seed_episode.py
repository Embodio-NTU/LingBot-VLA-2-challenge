"""One exact raw-seed expert check; never runs a learned policy."""
import argparse
import importlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import yaml


def run(a):
    root = Path(a.robotwin)
    # Accept either the RoboTwin checkout itself or the surrounding packaged
    # installation used on BlockElite workers.
    if not (root / 'env_cfg').is_dir() and (root / 'RoboTwin').is_dir():
        root = root / 'RoboTwin'
    sys.path.insert(0, str(root / 'description/utils'))
    sys.path.insert(0, str(root))
    from generate_episode_instructions import generate_episode_descriptions
    cfg_name = {'clean': 'demo_clean', 'randomized': 'demo_randomized'}[a.setting]
    cfg = yaml.safe_load((root / 'env_cfg/task_config' / (cfg_name + '.yml')).read_text())
    cfg.update(task_name=a.task, task_config=cfg_name, embodiment_name='aloha-agilex',
               render_freq=0, save_data=False, collect_data=False, eval_video_log=False,
               need_plan=True, eval_mode=True, save_path=str(Path(a.output).parent / 'scratch'))
    robot = root / 'assets/embodiments/aloha-agilex'
    rc = yaml.safe_load((robot / 'config.yml').read_text())
    cfg.update(left_robot_file=str(robot), right_robot_file=str(robot), dual_arm_embodied=True,
               left_embodiment_config=rc, right_embodiment_config=rc)
    env = None
    start = time.time()
    stage = 'initialization'
    plan = check = None
    info = None
    def setup():
        random.seed(a.seed)
        env.setup_demo(now_ep_num=a.seed, seed=a.seed, is_test=True, **cfg)
    try:
        env = getattr(importlib.import_module('envs.' + a.task), a.task)()
        setup()
        stage = 'expert_planning'
        info = env.play_once()
        env.close_env()
        plan = bool(env.plan_success)
        stage = 'expert_execution'
        check = bool(env.check_success()) if plan else None
        if not (plan and check):
            raise ValueError('Official expert validation did not succeed')
        stage = 'instruction'
        instruction = a.task
        try:
            choices = generate_episode_descriptions(a.task, [info.get('info', {})], 10,
                                                    seed=a.seed)[0].get(cfg['eval_instruction'])
            if choices:
                instruction = random.Random(f'{a.seed}:select').choice(choices)
        except Exception:
            traceback.print_exc()
        stage = 'eval_initialization'
        setup()
        scene = dict(joints=env.get_obs()['joint_action']['vector'].tolist(), actors=[
            dict(name=x.name, pose=np.r_[x.get_pose().p, x.get_pose().q].tolist())
            for x in env.scene.get_all_actors()])
        result = dict(status='valid', task=a.task, setting=a.setting, seed=a.seed, index=a.seed,
                      instruction=instruction, instruction_type=cfg['eval_instruction'], policy_seed=0,
                      expert_info=info, expert_success=True, initial_scene=scene,
                      expert_plan_success=plan, expert_check_success=check,
                      screen_rule='official plan_success and check_success after close_env')
    except BaseException as exc:
        traceback.print_exc()
        result = dict(status='invalid_env', task=a.task, setting=a.setting, seed=a.seed,
                      error=repr(exc), failure_stage=stage, expert_plan_success=plan,
                      expert_check_success=check, expert_info=info)
    finally:
        if env is not None:
            try:
                env.close_env(clear_cache=True)
            except Exception:
                traceback.print_exc()
    result['seconds'] = time.time() - start
    with Path(a.output).open('x') as f:
        json.dump(result, f, indent=2)
    print('SEED_RESULT', result['status'], a.task, a.setting, a.seed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--robotwin', required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--setting', choices=['clean', 'randomized'], required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output', required=True)
    run(p.parse_args())
