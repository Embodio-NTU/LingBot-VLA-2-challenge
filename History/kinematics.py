"""One URDF-derived, fixed-base forward-kinematics implementation for both paths."""
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import torch
from torch import nn


def matrix_product(left,right):
    return (left[..., :,0:1]*right[...,0:1,:]
            +left[..., :,1:2]*right[...,1:2,:]+left[..., :,2:3]*right[...,2:3,:])


def rotate(rotation,vector):
    return rotation[..., :,0]*vector[...,0:1]+rotation[..., :,1]*vector[...,1:2]+rotation[..., :,2]*vector[...,2:3]


def rpy_matrix(values):
    roll,pitch,yaw=values
    cosine_roll,sine_roll=math.cos(roll),math.sin(roll)
    cosine_pitch,sine_pitch=math.cos(pitch),math.sin(pitch)
    cosine_yaw,sine_yaw=math.cos(yaw),math.sin(yaw)
    return [[cosine_yaw*cosine_pitch,cosine_yaw*sine_pitch*sine_roll-sine_yaw*cosine_roll,cosine_yaw*sine_pitch*cosine_roll+sine_yaw*sine_roll],
            [sine_yaw*cosine_pitch,sine_yaw*sine_pitch*sine_roll+cosine_yaw*cosine_roll,sine_yaw*sine_pitch*cosine_roll-cosine_yaw*sine_roll],
            [-sine_pitch,cosine_pitch*sine_roll,cosine_pitch*cosine_roll]]


def urdf_kinematics(path,robot_config,base=None):
    content=Path(path).read_bytes()
    robot=ET.fromstring(content)
    parents={joint.find('child').get('link'):joint for joint in robot.findall('joint')}
    roots={joint.find('parent').get('link') for joint in robot.findall('joint')}-set(parents)
    if base is None:
        if len(roots)!=1:raise ValueError('URDF must have exactly one fixed articulation root')
        base=next(iter(roots))
    chains=[]
    for arm,tip in enumerate(robot_config['move_group']):
        link=tip;chain=[];visited=set()
        names=robot_config['arm_joints_name'][arm]
        indices=[index+7*arm for index in range(6)]
        while link!=base:
            if link in visited or link not in parents:raise ValueError('URDF chain does not reach fixed base')
            visited.add(link);joint=parents[link];name=joint.get('name');joint_type=joint.get('type')
            if joint_type not in ('fixed','revolute','continuous'):raise ValueError('Unsupported arm joint type')
            if joint_type!='fixed' and name not in names:raise ValueError('Unspecified arm drive joint')
            origin=joint.find('origin');axis=joint.find('axis')
            xyz=[float(value) for value in (origin.get('xyz','0 0 0') if origin is not None else '0 0 0').split()]
            angles=[float(value) for value in (origin.get('rpy','0 0 0') if origin is not None else '0 0 0').split()]
            direction=[float(value) for value in (axis.get('xyz','1 0 0') if axis is not None else '1 0 0').split()]
            chain.append(dict(name=name,type=joint_type,index=indices[names.index(name)] if name in names else -1,
                translation=xyz,rotation=rpy_matrix(angles),axis=direction))
            link=joint.find('parent').get('link')
        chain.reverse()
        if {entry['name'] for entry in chain if entry['type']!='fixed'}!=set(names):
            raise ValueError('FK must include all six commanded joints per arm')
        chains.append(chain)
    rotation=matrix_product(torch.tensor(robot_config['global_trans_matrix'],dtype=torch.float64),
                            torch.tensor(robot_config['delta_matrix'],dtype=torch.float64)).tolist()
    return dict(version=1,base=base,tips=robot_config['move_group'],chains=chains,
        tool_rotation=rotation,tool_translation=[float(robot_config['gripper_bias'])-.12,0.,0.],
        urdf_sha256=hashlib.sha256(content).hexdigest(),
        meaning='FK of drive targets; fixed URDF base axes, RoboTwin endpose convention; not measured motion')


class DualArmFK(nn.Module):
    def __init__(self,config):
        super().__init__()
        if config.get('version')!=1 or len(config['chains'])!=2:raise ValueError('Invalid FK contract')
        self.config=config
        for arm,chain in enumerate(config['chains']):
            self.register_buffer(f'origin_rotation_{arm}',torch.tensor([entry['rotation'] for entry in chain],dtype=torch.float32))
            self.register_buffer(f'origin_translation_{arm}',torch.tensor([entry['translation'] for entry in chain],dtype=torch.float32))
            axes=torch.tensor([entry['axis'] for entry in chain],dtype=torch.float32)
            if (axes.norm(dim=-1)<1e-8).any():raise ValueError('Zero URDF joint axis')
            self.register_buffer(f'axis_{arm}',axes/axes.norm(dim=-1,keepdim=True))
        self.register_buffer('tool_rotation',torch.tensor(config['tool_rotation'],dtype=torch.float32))
        self.register_buffer('tool_translation',torch.tensor(config['tool_translation'],dtype=torch.float32))

    def forward(self,targets):
        if targets.shape[-1]!=14 or not torch.isfinite(targets).all():raise ValueError('FK requires finite14D targets')
        positions=[];rotations=[]
        for arm,chain in enumerate(self.config['chains']):
            rotation=torch.eye(3,device=targets.device,dtype=targets.dtype).expand(*targets.shape[:-1],3,3)
            position=torch.zeros(*targets.shape[:-1],3,device=targets.device,dtype=targets.dtype)
            for index,entry in enumerate(chain):
                origin_rotation=getattr(self,f'origin_rotation_{arm}')[index].to(targets)
                origin_translation=getattr(self,f'origin_translation_{arm}')[index].to(targets)
                position=position+rotate(rotation,origin_translation)
                rotation=matrix_product(rotation,origin_rotation)
                if entry['index']<0:continue
                axis=getattr(self,f'axis_{arm}')[index].to(targets)
                angle=targets[...,entry['index']]
                cosine=angle.cos()[...,None,None];sine=angle.sin()[...,None,None]
                axis_x,axis_y,axis_z=axis.unbind()
                zero=axis_x*0
                skew=torch.stack((zero,-axis_z,axis_y,axis_z,zero,-axis_x,-axis_y,axis_x,zero)).reshape(3,3)
                outer=axis[:,None]*axis[None,:]
                motion=cosine*torch.eye(3,device=targets.device,dtype=targets.dtype)+(1-cosine)*outer+sine*skew
                rotation=matrix_product(rotation,motion)
            rotation=matrix_product(rotation,self.tool_rotation.to(targets))
            position=position+rotate(rotation,self.tool_translation.to(targets))
            positions.append(position);rotations.append(rotation)
        return torch.stack(positions,-2),torch.stack(rotations,-3)


def pose_history_features(raw,valid,offsets,fk):
    positions,rotations=fk(raw)
    cumulative=positions[:,1:]-positions[:,:1]
    relative=matrix_product(rotations[:,:1].transpose(-1,-2),rotations[:,1:])
    rotation6d=relative[...,:2].transpose(-1,-2).flatten(-2)
    pose=torch.cat((cumulative,rotation6d),-1).flatten(-2)
    delta=offsets-torch.cat((torch.zeros_like(offsets[:,:1]),offsets[:,:-1]),1)
    previous_valid=torch.cat((torch.ones_like(valid[:,:1]),valid[:,:-1]),1)
    velocity_valid=valid & previous_valid & (delta.abs()>1e-6)
    denominator=torch.where(velocity_valid,delta,torch.ones_like(delta))
    velocity=(positions[:,1:]-positions[:,:-1])/denominator[...,None,None]
    velocity=velocity.flatten(-2).masked_fill(~velocity_valid[...,None],0)
    grippers=raw[:,1:,[6,13]]
    features=torch.cat((pose,velocity,grippers),-1).masked_fill(~valid[...,None],0)
    return features,velocity_valid
