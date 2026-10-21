import unittest
from types import SimpleNamespace

import torch

from History.memory import HistoryEncoder
from History.target_memory import (ARM_INDICES, SPARSE_OFFSETS, TargetEpisodeHistory,
                                   target_features, target_windows, validate_target_request)
from History.evaluation.runtime import SessionMemory
from History.training import HistoryTraining


class SparseMemoryTests(unittest.TestCase):
    def setUp(self):
        self.kind = 'target_sparse96'
        self.targets = torch.arange(150*14, dtype=torch.float32).reshape(150,14)/1000

    def test_training_online_windows_exact_at_every_step_and_reset(self):
        buffer = TargetEpisodeHistory(self.kind)
        buffer.reset(self.targets[0])
        for step in range(150):
            if step:
                buffer.append(step,self.targets[step])
            raw, valid = target_windows(self.targets[:,list(ARM_INDICES)], [step])
            request = buffer.request()
            self.assertTrue(torch.equal(raw[0], torch.as_tensor(request['history_raw'])))
            self.assertTrue(torch.equal(valid[0], torch.tensor(request['history_valid'])))
            observed = validate_target_request(request, step, kind=self.kind)
            self.assertEqual(observed is not None, step >= 6)
            self.assertEqual(buffer.eligible(), step >= 6)
            features = target_features(raw, valid=valid, kind=self.kind)
            self.assertEqual(features.shape, (1,10,20))
            torch.testing.assert_close(features[0,:,-2], -torch.tensor(SPARSE_OFFSETS)/96)
            self.assertEqual(features[...,:18][~valid].count_nonzero(), 0)
        buffer.reset(self.targets[0])
        self.assertFalse(buffer.eligible())
        self.assertFalse(any(buffer.request()['history_valid']))

    def test_missing_mask_offsets_or_values_fail_even_during_partial_history(self):
        buffer = TargetEpisodeHistory(self.kind)
        buffer.reset(self.targets[0])
        for step in range(1,7):
            buffer.append(step, self.targets[step])
        for key in ('history_raw','history_valid','history_offsets'):
            broken = {name:value for name,value in buffer.request().items() if name != key}
            with self.assertRaises(ValueError):
                validate_target_request(broken,6,kind=self.kind)
        request = buffer.request()
        request['history_valid'][2] = True
        with self.assertRaises(ValueError):
            validate_target_request(request,6,kind=self.kind)

    def test_invalid_normalized_slots_zero_and_noise_independent(self):
        raw, valid = target_windows(self.targets[:,list(ARM_INDICES)], [6,95,96])
        before = torch.get_rng_state().clone()
        clean = target_features(raw, valid=valid, kind=self.kind)
        noisy = target_features(raw,valid=valid,kind=self.kind,noise_std=.002,
                                generator=torch.Generator().manual_seed(33))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(noisy[...,:18][~valid].count_nonzero(),0)
        self.assertLessEqual(float((clean[...,:12]-noisy[...,:12]).abs().max()),.006001)
        encoder = HistoryEncoder(torch.ones(18), torch.ones(18),kind=self.kind)
        captured = []
        encoder.frame.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        token = torch.randn(3,768)
        combined,residual = encoder(noisy,torch.ones(3,dtype=torch.bool),token)
        self.assertEqual(sum(parameter.numel() for parameter in encoder.parameters()),70368)
        self.assertTrue(torch.equal(combined,token))
        self.assertEqual(residual.count_nonzero(),0)
        self.assertEqual(captured[0][...,:18][~valid].count_nonzero(),0)
        self.assertTrue(torch.equal(captured[0][...,-1].bool(),valid))

    def test_train_and_online_residual_exact_with_partial_validity(self):
        encoder = HistoryEncoder(kind=self.kind)
        with torch.no_grad():
            encoder.output.weight.fill_(.01)
        training = HistoryTraining.__new__(HistoryTraining)
        training.enabled = True
        training.kind,training.spec,training.encoder = self.kind,encoder.spec,encoder
        training.args = SimpleNamespace(history_dropout=0.)
        training.generator = torch.Generator().manual_seed(3)
        training.micro_metrics = []
        raw,valid = target_windows(self.targets[:,list(ARM_INDICES)], [0,3,6,35])
        batch = dict(history_raw=raw,history_valid=valid)
        training.prepare(batch)
        self.assertEqual(batch['state_residual'][:2].count_nonzero(),0)
        training.args.history_dropout = 1.
        hook = encoder.frame.register_forward_pre_hook(lambda *args: self.fail('Dropped branch executed'))
        batch = dict(history_raw=raw,history_valid=valid)
        training.prepare(batch)
        self.assertEqual(batch['state_residual'].count_nonzero(),0)
        hook.remove()
        buffer = TargetEpisodeHistory(self.kind)
        buffer.reset(self.targets[0])
        session = SessionMemory(encoder,'normal',35,0)
        session.prepare(dict(buffer.request(),**{'observation.state':self.targets[0],
            '_executed_step':0,'_executed_since_last':0}))
        session.acknowledge(False)
        for step in range(1,7):
            buffer.append(step,self.targets[step])
        request = dict(buffer.request(),**{'observation.state':self.targets[6],
            '_executed_step':6,'_executed_since_last':6})
        online,used = session.prepare(request)
        raw,valid = target_windows(self.targets[:,list(ARM_INDICES)], [6])
        _,offline = encoder(target_features(raw,valid=valid,kind=self.kind),torch.tensor([True]),torch.zeros(1,768))
        self.assertTrue(used)
        self.assertTrue(torch.equal(online,offline))

    def test_partial_shuffle_preserves_invalid_slots(self):
        buffer = TargetEpisodeHistory(self.kind)
        buffer.reset(self.targets[0])
        for step in range(1,7):
            buffer.append(step,self.targets[step])
        encoder = HistoryEncoder(kind=self.kind)
        captured = []
        encoder.frame.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
        session = SessionMemory(encoder,'shuffle',35,0)
        session.calls=1
        session.prepare(dict(buffer.request(),**{'observation.state':self.targets[6],
            '_executed_step':6,'_executed_since_last':6}))
        self.assertEqual(captured[0][0,2:,:18].count_nonzero(),0)
        self.assertEqual(captured[0][0,:,-1].sum(),2)

    def test_gradient_start_and_exact_restore(self):
        raw,valid = target_windows(self.targets[:,list(ARM_INDICES)], [6,35,96])
        features = target_features(raw,valid=valid,kind=self.kind)
        encoder = HistoryEncoder(kind=self.kind)
        optimizer = torch.optim.AdamW(encoder.parameters(),lr=.001,weight_decay=0)
        token = torch.ones(3,768)
        enabled = torch.ones(3,dtype=torch.bool)
        for step in range(50):
            optimizer.zero_grad()
            combined,_ = encoder(features,enabled,token)
            (combined-1.1).square().mean().backward()
            self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in encoder.parameters()))
            if step==0:
                self.assertEqual(encoder.frame.weight.grad.count_nonzero(),0)
                self.assertGreater(encoder.output.weight.grad.norm(),0)
            optimizer.step()
        self.assertTrue(all(parameter.grad.norm()>0 for parameter in encoder.parameters()))
        restored = HistoryEncoder(kind=self.kind)
        restored.load_state_dict(encoder.state_dict(),strict=True)
        self.assertTrue(torch.equal(encoder(features,enabled,token)[0],restored(features,enabled,token)[0]))


if __name__ == '__main__':
    unittest.main()
