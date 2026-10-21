"""Verify the actual embodiment against independent homogeneous URDF evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from History.kinematics import DualArmFK, urdf_kinematics
from History.target_memory import TargetEpisodeHistory, target_windows, target_features


def verify(urdf, config):
    contract=urdf_kinematics(urdf,config)
    fk=DualArmFK(contract)
    root=ET.fromstring(Path(urdf).read_bytes())
    parents={joint.find('child').get('link'):joint for joint in root.findall('joint')}
    targets=np.random.default_rng(8042).uniform(-1.,1.,(128,14)).astype(np.float32)
    targets[:,[6,13]]=np.random.default_rng(8043).uniform(0,1,(128,2))
    expected=np.zeros((128,2,4,4))
    for arm,tip in enumerate(config['move_group']):
        path=[];link=tip
        while link!=contract['base']:
            joint=parents[link];path.insert(0,joint);link=joint.find('parent').get('link')
        for row,target in enumerate(targets):
            transform=np.eye(4)
            for joint in path:
                origin=np.eye(4);element=joint.find('origin')
                if element is not None:
                    origin[:3,3]=np.fromstring(element.get('xyz','0 0 0'),sep=' ')
                    origin[:3,:3]=Rotation.from_euler('xyz',np.fromstring(element.get('rpy','0 0 0'),sep=' ')).as_matrix()
                transform=transform@origin
                if joint.get('type')=='fixed':continue
                index=config['arm_joints_name'][arm].index(joint.get('name'))+7*arm
                axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ');axis=axis/np.linalg.norm(axis)
                rotation=np.eye(4);rotation[:3,:3]=Rotation.from_rotvec(axis*target[index]).as_matrix()
                transform=transform@rotation
            tool=np.eye(4);tool[:3,:3]=np.array(config['global_trans_matrix'])@np.array(config['delta_matrix'])
            tool[0,3]=config['gripper_bias']-.12
            expected[row,arm]=transform@tool
    position,rotation=fk(torch.from_numpy(targets))
    position_error=float(np.max(np.abs(position.numpy()-expected[...,:3,3])))
    rotation_error=float(np.max(np.abs(rotation.numpy()-expected[...,:3,:3])))
    memory=TargetEpisodeHistory('target_v2')
    exact=True
    for step,target in enumerate(targets):
        memory.append(step,target)
        raw,valid=target_windows(targets,[step],kind='target_v2')
        online=memory.request()
        offline_features=target_features(raw,valid=valid,kind='target_v2',fk=fk)
        online_features=target_features(torch.as_tensor(online['history_raw'])[None],
            valid=torch.tensor(online['history_valid'])[None],kind='target_v2',fk=fk)
        exact=exact and torch.equal(offline_features,online_features)
    passed=position_error<=1e-6 and rotation_error<=1e-6 and exact
    return dict(passed=passed,urdf_sha256=contract['urdf_sha256'],base=contract['base'],samples=128,
        position_max_abs_m=position_error,rotation_matrix_max_abs=rotation_error,
        train_online_features_bitwise_exact=exact,reference='independent XML chain + scipy homogeneous transforms',
        gripper_representation='absolute_and_full_prefix_clock_v1')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('urdf','robot-config','output'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args()
    result=verify(args.urdf,yaml.safe_load(Path(args.robot_config).read_text()))
    with Path(args.output).open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result))
    if not result['passed']:raise RuntimeError('Actual embodiment FK validation failed')
