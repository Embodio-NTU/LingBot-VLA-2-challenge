import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from History.gripper import augmented_switch_features, sample_grippers, switch_features, validate_global
from History.kinematics import DualArmFK, urdf_kinematics
from History.memory import HistoryEncoder
from History.perturbations import DENSE_LENGTH, make_generators, perturb_history, oscillate
from History.target_memory import SPARSE_OFFSETS, TargetEpisodeHistory, target_features, target_windows, validate_target_request
from History.evaluation.runtime import SessionMemory
from History.ambiguity import ambiguity_masks


def fixture_kinematics():
    fragments=['<robot name="unit">']
    names=[];tips=[]
    for arm in range(2):
        joint_names=[]
        parent='base_link'
        for index in range(6):
            name=f'arm{arm}_joint{index}'
            child=f'arm{arm}_link{index}'
            joint_names.append(name)
            fragments.append(f'<joint name="{name}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
                f'<origin xyz="0.1 {arm*.2} 0.04" rpy="0.1 0.2 0.3"/><axis xyz="0 0 1"/></joint>')
            parent=child
        names.append(joint_names);tips.append(parent)
    fragments.append('</robot>')
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'arm.urdf'
        path.write_text(''.join(fragments))
        return urdf_kinematics(path,dict(move_group=tips,arm_joints_name=names,gripper_bias=.12,
            global_trans_matrix=np.diag([1,-1,-1]).tolist(),delta_matrix=np.eye(3).tolist()))


def sequence(length=320):
    steps=torch.arange(length,dtype=torch.float32)
    targets=torch.sin(steps[:,None]*.04+torch.arange(14)[None]*.1)*.3
    targets[:,6]=(steps<17).float()
    targets[:,13]=(steps<111).float()
    return targets


class GripperTests(unittest.TestCase):
    def test_full_prefix_clock_threshold_clipping_and_no_switch_flag(self):
        commands=torch.ones(1,251,2)
        commands[:,7:,0]=.499
        commands[:,250,0]=.5
        torch.testing.assert_close(switch_features(commands),torch.tensor([[0.,1.,1.,0.]]),rtol=0,atol=0)
        commands[:,250,0]=.499
        torch.testing.assert_close(switch_features(commands),torch.tensor([[1.,1.,1.,0.]]),rtol=0,atol=0)
        with self.assertRaises(ValueError):validate_global([.1,0,0.,1],30)
        with self.assertRaises(ValueError):switch_features(commands,torch.arange(251)[None]%2==0)

    def test_warp_and_pause_recompute_clock_from_complete_prefix(self):
        commands=torch.ones(1,61,2)
        commands[:,20:]=0
        steps=torch.tensor([60])
        normal=augmented_switch_features(commands,steps,torch.tensor([1.]))
        fast=augmented_switch_features(commands,steps,torch.tensor([1.25]))
        torch.testing.assert_close(normal,torch.tensor([[.2,1.,.2,1.]]),rtol=0,atol=0)
        torch.testing.assert_close(fast,torch.tensor([[.16,1.,.16,1.]]),rtol=0,atol=0)
        paused=augmented_switch_features(commands,steps,torch.tensor([1.]),torch.tensor([[10.,50.]]))
        torch.testing.assert_close(paused,torch.tensor([[9/200,1.,9/200,1.]]),rtol=0,atol=0)
        never=torch.ones(1,61,2)
        torch.testing.assert_close(augmented_switch_features(never,steps,torch.tensor([1.25])),
            torch.tensor([[48/200,0.,48/200,0.]]),rtol=0,atol=0)

    def test_online_training_clocks_exact_including_switch_older_than_buffer(self):
        targets=sequence()
        memory=TargetEpisodeHistory('target_v2')
        for step,row in enumerate(targets):
            memory.append(step,row)
            online=memory.request()
            offline=switch_features(targets[None,:step+1,[6,13]])[0]
            self.assertTrue(torch.equal(torch.as_tensor(online['history_gripper_global']),offline))
            validate_target_request(online,step,kind='target_v2')
        self.assertEqual(len(memory.values),97)
        self.assertEqual(len(memory.grippers),320)
        memory.reset(targets[0])
        self.assertEqual(torch.as_tensor(memory.request()['history_gripper_global']).count_nonzero(),0)


class V2MemoryTests(unittest.TestCase):
    def setUp(self):
        self.config=fixture_kinematics()
        self.fk=DualArmFK(self.config)

    def test_fk_against_independent_homogeneous_reference(self):
        targets=sequence(9)
        positions,rotations=self.fk(targets)
        for row in range(len(targets)):
            for arm in range(2):
                transform=np.eye(4)
                for index in range(6):
                    origin=np.eye(4)
                    origin[:3,:3]=Rotation.from_euler('xyz',[.1,.2,.3]).as_matrix()
                    origin[:3,3]=[.1,arm*.2,.04]
                    joint=np.eye(4)
                    joint[:3,:3]=Rotation.from_rotvec([0,0,float(targets[row,index+7*arm])]).as_matrix()
                    transform=transform@origin@joint
                np.testing.assert_allclose(positions[row,arm],transform[:3,3],atol=5e-7,rtol=0)
                np.testing.assert_allclose(rotations[row,arm],transform[:3,:3]@np.diag([1,-1,-1]),atol=5e-7,rtol=0)
        stacked=self.fk(targets.reshape(3,3,14))
        self.assertTrue(torch.equal(positions,stacked[0].reshape(9,2,3)))

    def test_absolute_gripper_masks_zero_init_and_full_online_path(self):
        targets=sequence(130)
        memory=TargetEpisodeHistory('target_v2')
        encoder=HistoryEncoder(kind='target_v2',kinematics=self.config)
        self.assertEqual(sum(parameter.numel() for parameter in encoder.parameters()),239394)
        with torch.no_grad():encoder.state_gate.zero_();encoder.action_gate.zero_()
        for step in range(130):
            memory.append(step,targets[step])
            if step not in (0,3,6,18,35,96,129):continue
            request=memory.request()
            raw,valid=target_windows(targets,[step],kind='target_v2')
            self.assertTrue(torch.equal(raw[0],torch.as_tensor(request['history_raw'])))
            features=target_features(raw,valid=valid,kind='target_v2',fk=self.fk)
            self.assertTrue(torch.equal(features[...,24:26][valid],raw[:,1:,[6,13]][valid]))
            self.assertEqual(features[...,:26][~valid].count_nonzero(),0)
            global_features=switch_features(targets[None,:step+1,[6,13]])
            token=torch.randn(1,768)
            output,residual=encoder(features,valid.sum(-1)>=2,token,global_features)
            self.assertTrue(torch.equal(output,token))
            self.assertEqual(residual.count_nonzero(),0)
        with torch.no_grad():encoder.state_gate.fill_(.05);encoder.action_gate.fill_(.05)
        memory=TargetEpisodeHistory('target_v2')
        memory.reset(targets[0])
        session=SessionMemory(encoder,'normal',35,42)
        for step in (0,35,70,105):
            while memory.step<step:memory.append(memory.step+1,targets[memory.step+1])
            request=dict(memory.request(),**{'_executed_since_last':0 if step==0 else 35,
                '_executed_step':step,'observation.state':targets[step]})
            online,used=session.prepare(request)
            session.acknowledge(used)
            if not used:continue
            raw,valid=target_windows(targets,[step],kind='target_v2')
            offline_features=target_features(raw,valid=valid,kind='target_v2',fk=encoder.fk)
            globals_offline=switch_features(targets[None,:step+1,[6,13]])
            _,offline,offline_action=encoder(offline_features,torch.tensor([True]),torch.zeros(1,768),globals_offline,return_action=True)
            self.assertTrue(torch.equal(offline,online['state']))
            self.assertTrue(torch.equal(offline_action,online['action']))
        missing=dict(request);missing.pop('history_gripper_global')
        with self.assertRaises(ValueError):validate_target_request(missing,105,kind='target_v2')

    def test_perturbations_do_not_touch_labels_grippers_or_global_rng(self):
        targets=sequence(320)
        steps=torch.tensor([6,35,96,200,319]*10)
        indices=steps[:,None]-torch.arange(DENSE_LENGTH)[None]
        dense=targets[indices.clamp_min(0)].masked_fill((indices<0)[...,None],0)
        source=targets[None,:,[6,13]].expand(len(steps),-1,-1).clone()
        source.masked_fill_((torch.arange(320)[None]>steps[:,None])[...,None],0)
        original=dense.clone();original_grippers=source.clone();rng=torch.get_rng_state().clone()
        features,active,metrics,details=perturb_history(dense,steps,make_generators('cpu',42),self.fk,source)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(torch.equal(dense,original))
        self.assertTrue(torch.equal(source,original_grippers))
        self.assertEqual(details['noise'][...,[6,13]].count_nonzero(),0)
        expected,valid=sample_grippers(source,steps,details['source_offsets'])
        for sample in range(len(steps)):
            recent,old=details['pause_ranges'][sample]
            if recent>=0:
                selected=(details['source_offsets'][sample]>=recent)&(details['source_offsets'][sample]<=old)
                origin,_=sample_grippers(source[sample:sample+1],steps[sample:sample+1],old.reshape(1,1))
                expected[sample,selected]=origin[0,0]
        mask=details['valid']
        torch.testing.assert_close(details['raw'][:,1:,[6,13]][mask],expected[mask],atol=2e-6,rtol=0)
        self.assertEqual(features[...,:26][~mask].count_nonzero(),0)
        self.assertTrue(torch.equal(active,mask.sum(-1)>=2))
        self.assertGreater(metrics['scale_triggered'],0)
        self.assertGreater(metrics['pause_applied'],0)
        self.assertGreater(metrics['oscillation_applied'],0)
        self.assertLessEqual(float(details['noise'].abs().max()),.006001)
        repeat=perturb_history(dense,steps,make_generators('cpu',42),self.fk,source)
        self.assertTrue(torch.equal(features,repeat[0]))

    def test_independent_oscillation_stream_and_gripper_exclusion(self):
        history=torch.ones(2,10,14)
        valid=torch.ones(2,10,dtype=torch.bool)
        offsets=torch.tensor(SPARSE_OFFSETS)[None].expand(2,-1)
        perturbed,details=oscillate(history,valid,offsets,torch.Generator().manual_seed(9),probability=1)
        self.assertTrue(torch.equal(perturbed[...,[6,13]],history[...,[6,13]]))
        self.assertTrue(torch.equal(perturbed[:,6:],history[:,6:]))
        self.assertTrue(((details['joint_mask'].sum(-1)>=1)&(details['joint_mask'].sum(-1)<=3)).all())

    def test_ambiguity_marks_reversal_pause_and_gripper_events(self):
        targets=np.zeros((100,14));targets[:,[6,13]]=1
        targets[:,0]=np.r_[np.arange(30)*.01,.3-np.arange(30)*.01,np.zeros(40)]
        targets[80:,6]=0
        masks=ambiguity_masks(targets)
        self.assertTrue(masks['reversal'][30])
        self.assertTrue(masks['pause'][65])
        self.assertTrue(masks['gripper'][70:91].all())
        self.assertFalse(masks['gripper'][69])


if __name__=='__main__':unittest.main()
