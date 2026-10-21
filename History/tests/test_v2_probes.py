import json
import random
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from History.gripper import switch_features
from History.memory import HistoryEncoder
from History.metrics import residual_metrics,add_residual_fp32
from History.probes import isolated_rng,history_residual
from History.state_audit import fingerprint
from History.target_memory import target_windows,target_features
from History.tests.test_v2_memory import fixture_kinematics,sequence


class V2ProbeTests(unittest.TestCase):
    def test_residual_active_and_centered_denominators(self):
        state=torch.ones(4,2)
        residual=torch.tensor([[0.,0.],[2.,2.],[4.,4.],[0.,0.]])
        active=torch.tensor([False,True,True,False])
        metrics=residual_metrics(residual,state,active)
        self.assertAlmostEqual(float(metrics['history/residual_ratio_mean']),1.5)
        self.assertAlmostEqual(float(metrics['history/residual_ratio_active_mean']),3.)
        self.assertAlmostEqual(float(metrics['history/residual_centered_ratio_active_mean']),1.)
        zero=residual_metrics(torch.zeros_like(state),state,~torch.ones(4,dtype=torch.bool))
        self.assertTrue(all(value==0 for key,value in zero.items() if key!='history/bf16_unchanged_fraction'))
        self.assertEqual(zero['history/bf16_unchanged_fraction'],1)

    def test_probe_randomness_restored_on_success_and_error(self):
        def snapshot():return fingerprint(dict(cpu=torch.get_rng_state(),python=random.getstate(),numpy=np.random.get_state()))
        before=snapshot()
        with isolated_rng(7):
            observed=(random.random(),np.random.rand(),torch.rand(3))
        self.assertEqual(before,snapshot())
        with isolated_rng(7):
            self.assertEqual(observed[0],random.random())
            self.assertEqual(observed[1],np.random.rand())
            self.assertTrue(torch.equal(observed[2],torch.rand(3)))
        with self.assertRaises(RuntimeError):
            with isolated_rng(8):
                random.random();np.random.rand();torch.rand(1)
                raise RuntimeError('injected probe failure')
        self.assertEqual(before,snapshot())

    def test_probe_conditions_preserve_query_and_labels_and_noise(self):
        targets=sequence()
        raw,valid=target_windows(targets,[96,200],kind='target_v2')
        globals=torch.cat([switch_features(targets[None,:step+1,[6,13]]) for step in (96,200)])
        batch=dict(history_raw=raw,history_valid=valid,history_gripper_global=globals,
            actions=torch.randn(2,50,55),state=torch.randn(2,55),noise=torch.randn(2,50,55),time=torch.tensor([.2,.8]))
        donor=dict(batch,history_raw=raw.flip(0),history_gripper_global=globals.flip(0))
        encoder=HistoryEncoder(kind='target_v2',kinematics=fixture_kinematics())
        with torch.no_grad():encoder.output.weight.normal_(std=.01)
        history=SimpleNamespace(enabled=True,encoder=encoder)
        before=fingerprint(batch)
        normal,normal_action,active=history_residual(batch,history,'normal')
        off,off_action,_=history_residual(batch,history,'off')
        other,other_action,_=history_residual(batch,history,'other_episode',donor)
        noisy,noisy_action,_=history_residual(batch,history,'oscillation')
        self.assertIsNone(off)
        self.assertTrue(active.all())
        self.assertFalse(torch.equal(normal,other))
        self.assertFalse(torch.equal(normal,noisy))
        self.assertIsNone(off_action)
        self.assertFalse(torch.equal(normal_action,other_action))
        self.assertFalse(torch.equal(normal_action,noisy_action))
        self.assertEqual(before,fingerprint(batch))

    def test_gated_gradient_start_and_disabled_global_bypass(self):
        targets=sequence()
        raw,valid=target_windows(targets,[96,200],kind='target_v2')
        encoder=HistoryEncoder(kind='target_v2',kinematics=fixture_kinematics())
        features=target_features(raw,valid=valid,kind='target_v2',fk=encoder.fk)
        global_features=torch.cat([switch_features(targets[None,:step+1,[6,13]]) for step in (96,200)])
        optimizer=torch.optim.AdamW(encoder.parameters(),lr=.001,weight_decay=0)
        token=torch.ones(2,768)
        for step in range(50):
            optimizer.zero_grad()
            output,_,action=encoder(features,torch.ones(2,dtype=torch.bool),token,global_features,return_action=True)
            ((output-1.1).square().mean()+(action-.1).square().mean()).backward()
            if step==0:
                self.assertGreater(encoder.frame.weight.grad.norm(),0)
                self.assertGreater(float(encoder.output.weight.grad.norm()),0)
                self.assertGreater(float(encoder.state_gate.grad.abs()),0)
                self.assertGreater(float(encoder.action_gate.grad.abs()),0)
            optimizer.step()
        self.assertTrue(all(parameter.grad.norm()>0 for parameter in encoder.parameters()))
        def fail(*args):raise AssertionError('Dropped encoder branch ran')
        handle=encoder.frame.register_forward_pre_hook(fail)
        output,residual=encoder(None,torch.zeros(2,dtype=torch.bool),token,None)
        handle.remove()
        self.assertTrue(torch.equal(output,token));self.assertEqual(residual.count_nonzero(),0)
        restored=HistoryEncoder(kind='target_v2',kinematics=fixture_kinematics())
        restored.load_state_dict(encoder.state_dict(),strict=True)
        self.assertTrue(torch.equal(encoder(features,torch.ones(2,dtype=torch.bool),token,global_features)[0],
            restored(features,torch.ones(2,dtype=torch.bool),token,global_features)[0]))

    def test_fp32_addition_and_zero_gate_bitwise_identity(self):
        token=torch.tensor([[1.,-2.,.0625]],dtype=torch.bfloat16)
        residual=torch.tensor([[.003914,-.007828,.000245]])
        actual=add_residual_fp32(token,residual)
        self.assertTrue(torch.equal(actual,(token.float()+residual).to(torch.bfloat16)))
        self.assertTrue(torch.equal(add_residual_fp32(token,torch.zeros_like(residual)),token))
        encoder=HistoryEncoder(kind='target_v2',kinematics=fixture_kinematics())
        self.assertAlmostEqual(float(encoder.state_gate.detach()),.05,places=7)
        self.assertAlmostEqual(float(encoder.action_gate.detach()),.05,places=7)
        targets=sequence();raw,valid=target_windows(targets,[96],kind='target_v2')
        features=target_features(raw,valid=valid,kind='target_v2',fk=encoder.fk)
        global_features=switch_features(targets[None,:97,[6,13]])
        state=torch.ones(1,768,dtype=torch.bfloat16)
        with torch.no_grad():encoder.state_gate.zero_();encoder.action_gate.zero_()
        combined,residual,action=encoder(features,torch.tensor([True]),state,global_features,return_action=True)
        self.assertTrue(torch.equal(combined,state))
        self.assertEqual(residual.count_nonzero(),0);self.assertEqual(action.count_nonzero(),0)


if __name__=='__main__':unittest.main()
