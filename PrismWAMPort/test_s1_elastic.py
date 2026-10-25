"""CPU contracts and fault injection. No data/model download or GPU allocation."""
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from s1_elastic import (CheckpointStore, ElasticOptimizer, GlobalSampler, atomic_json,
                        load_distributed, partition_update, save_distributed)
from s1_logic import S1Config, generator
from s1_elastic_train import iter_batches
from s1_supervisor import (PIDFD, WorkerControl, acquire_gpus, foreign_devices, idle_devices,
                           is_owned, proc_identity, release, request_stop, require_pidfd,
                           signal_owned)


class SamplingTests(unittest.TestCase):
    def test_all_worlds_exact_distinct_and_no_epoch_skips(self):
        for size in (1024, 1025, 2053, 497344):
            stream = GlobalSampler(size, 42)
            consumed = []
            for step in range(12):
                batch = stream.next_update()
                self.assertEqual(len(set(i for i, _ in batch)), 1024)
                self.assertEqual([o for _, o in batch], list(range(step * 1024, (step + 1) * 1024)))
                consumed.extend(i for i, _ in batch)
                for world in (*range(1, 9), 11, 88, 120, 128):  # single node and multi-node
                    flattened = [v for rank in range(world) for mb in partition_update(batch, rank, world) for v in mb]
                    self.assertEqual(sorted(flattened), sorted(batch))
        with self.assertRaises(ValueError):
            list(partition_update(batch, 0, 129))
            for offset in range(0, len(consumed) - size + 1, size):
                self.assertEqual(set(consumed[offset:offset + size]), set(range(size)))

    def test_restore_and_world_change_do_not_change_rng_or_schedule(self):
        stream = GlobalSampler(2053, 42)
        for _ in range(5):
            stream.next_update()
        state = stream.state_dict()
        expected = stream.next_update()
        restored = GlobalSampler(2053, 42)
        restored.load_state_dict(state)
        self.assertEqual(expected, restored.next_update())
        traces = []
        config = S1Config()
        for world in range(1, 9):
            trace = {}
            for rank in range(world):
                for mb in partition_update(expected, rank, world):
                    for idx, ordinal in mb:
                        gen = generator(config.seed, 'train', ordinal)
                        trace[ordinal] = (idx, {k: bool(v) for k, v in config.decisions(5, gen).items()},
                                          torch.randn(10, generator=gen).tolist())
            traces.append(trace)
        self.assertTrue(all(x == traces[0] for x in traces))

    def test_weighted_gradient_matches_full_1024_mean_all_worlds(self):
        torch.manual_seed(12)
        x, y = torch.randn(1024, 4), torch.randn(1024, 2)
        initial = torch.randn(4, 2)
        full = torch.nn.Parameter(initial.clone())
        ((x @ full - y) ** 2).mean().backward()
        expected = full.grad.clone()
        config = S1Config(accumulation=32, microbatch=8, max_grad_norm=100.)
        for world in (*range(1, 9), 11, 88):
            grads = []
            for rank in range(world):
                parameter = torch.nn.Parameter(initial.clone())
                optim = ElasticOptimizer({'w': parameter}, config, rank, world)
                for mb in partition_update(list(zip(range(1024), range(1024))), rank, world):
                    ids = [i for i, _ in mb]
                    loss = ((x[ids] @ parameter - y[ids]) ** 2).mean()
                    optim.backward_samples(loss, len(ids))
                grads.append(optim.master['w'].grad)
            actual = sum(grads) / world
            torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-6)

    def test_microbatch_two_keeps_global_mean_and_uneven_tails(self):
        config=S1Config(microbatch=2,accumulation=64,max_grad_norm=100.)
        positions=list(zip(range(1024),range(1024)))
        for world in (1,3,4,7,8):
            grads=[];seen=[]
            for rank in range(world):
                p=torch.nn.Parameter(torch.tensor([.125]))
                optim=ElasticOptimizer({'w':p},config,rank,world)
                for rows in partition_update(positions,rank,world,2):
                    self.assertIn(len(rows),(1,2));seen.extend(rows)
                    x=torch.tensor([i/1024 for i,_ in rows])
                    optim.backward_samples((p-x).square().mean(),len(rows))
                grads.append(optim.master['w'].grad)
            self.assertEqual(sorted(seen),positions)
            expected=2*(.125-torch.arange(1024).float().mean()/1024)
            torch.testing.assert_close(sum(grads)/world,expected.reshape(1),rtol=2e-6,atol=2e-6)

    def test_nondivisor_microbatches_preserve_exact_sample_coverage(self):
        positions=list(zip(range(1024),range(1024)))
        for batch in (3,5,6,7,10,12,16,24,32):
            for world in (3,4,7,8):
                seen=[]
                for rank in range(world):
                    chunks=list(partition_update(positions,rank,world,batch))
                    self.assertTrue(all(1<=len(c)<=batch for c in chunks))
                    self.assertEqual(sum(map(len,chunks)),len(positions[rank::world]))
                    seen.extend(x for c in chunks for x in c)
                self.assertEqual(sorted(seen),positions)

    def test_incomplete_update_cannot_step_or_save(self):
        p = torch.nn.Parameter(torch.ones(2))
        optim = ElasticOptimizer({'w': p}, S1Config())
        optim.backward_samples(p.square().mean(), 1)
        with self.assertRaises(ValueError):
            optim.step()
        with self.assertRaises(ValueError):
            optim.state_dict()

    def test_uneven_cpu_prefetch_replays_without_hidden_sample_consumption(self):
        from dataclasses import replace
        class Dataset:
            def get(self, index, gen, photo, style):
                return {'index': index, 'random': torch.rand(3, generator=gen).tolist()}
        for world in (3, 5, 6, 7):
            plan = list(partition_update(GlobalSampler(2053, 7).next_update(), 0, world))
            config = S1Config(microbatch=8)
            traces = []
            for prefetch in (False, True):
                rows = []
                for positions, (samples, generators, decisions) in iter_batches(
                        Dataset(), plan, replace(config, cpu_prefetch=prefetch), 5):
                    rows.append((positions, samples, [torch.rand(2, generator=g).tolist() for g in generators],
                                 [{k: bool(v) for k, v in d.items()} for d in decisions]))
                traces.append(rows)
            self.assertEqual(traces[0], traces[1])


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = CheckpointStore(self.root / 'run', create=True)
        self.store.set_base({'weights': 'immutable-reference-not-a-copy', 'config': 'fixed'})

    def tearDown(self):
        self.temp.cleanup()

    def save(self, step, world=1):
        pending = self.store.begin(step, world)
        self.store.write(pending, 'state.pt', {'step': step, 'tensor': torch.arange(20)})
        for rank in range(world):
            self.store.write(pending, f'rng_{rank}.pt', {'rank': rank})
        return self.store.commit(pending)

    def test_interrupted_partial_write_ignored(self):
        old = self.save(5)
        partial = self.store.begin(10, 3)
        self.store.write(partial, 'state.pt', {'step': 10})
        self.assertEqual(self.store.latest(), old)
        with self.assertRaises(FileNotFoundError):
            self.store.commit(partial)
        self.assertEqual(self.store.latest(), old)

    def test_interruption_before_rename_does_not_advance_latest(self):
        old = self.save(5)
        with patch('s1_elastic.os.rename', side_effect=OSError('injected crash before rename')):
            with self.assertRaises(OSError):
                self.save(10)
        self.assertEqual(self.store.latest(), old)

    def test_interruption_after_rename_recovers_without_latest_pointer(self):
        old = self.save(5)
        real = atomic_json
        def crash(path, value):
            if Path(path).name == 'latest.json':
                raise OSError('injected crash after rename')
            return real(path, value)
        with patch('s1_elastic.atomic_json', side_effect=crash):
            with self.assertRaises(OSError):
                self.save(10)
        self.assertEqual(self.store.verify(self.store.latest())['step'], 10)
        self.assertTrue(old.exists())

    def test_checksum_corruption_falls_back_without_pruning_good_checkpoint(self):
        old = self.save(5)
        bad = self.save(10)
        (bad / 'state.pt').write_bytes(b'partial/truncated write')
        self.assertEqual(self.store.latest(), old)
        self.assertEqual(self.store.prune(), [])
        self.assertTrue(bad.exists())

    def test_manifest_marker_and_missing_rank_rejected(self):
        old = self.save(0)
        latest = self.save(5, 3)
        (latest / 'rng_2.pt').unlink()
        self.assertEqual(self.store.latest(), old)
        latest = self.save(10)
        atomic_json(latest / 'COMPLETE.json', {'manifest_sha256': 'bad'})
        self.assertEqual(self.store.latest(), old)

    def test_retention_5_25_100_and_foreign_isolation(self):
        foreign = self.root / 'unrelated_experiment'
        foreign.mkdir()
        (foreign / 'important').write_text('preserve')
        unowned = self.store.root / 'checkpoint_foreign'
        unowned.mkdir()
        (unowned / 'important').write_text('preserve')
        for step in range(0, 106, 5):
            self.save(step)
            self.store.prune()
            kept = [s for s, _ in self.store.valid()]
            if step == 80:
                self.assertEqual(kept, [0, 25, 50, 75, 80])
            if step == 100:
                self.assertEqual(kept, [0, 100])
        self.assertEqual([s for s, _ in self.store.valid()], [0, 100, 105])
        self.assertEqual((foreign / 'important').read_text(), 'preserve')
        self.assertEqual((unowned / 'important').read_text(), 'preserve')
        self.assertTrue((self.store.root / 'base.json').is_file())

    def test_no_adoption_of_existing_or_mismatched_base(self):
        with self.assertRaises(FileExistsError):
            CheckpointStore(self.store.root, create=True)
        with self.assertRaises(ValueError):
            self.store.set_base({'weights': 'changed'})

    def test_vae_mode_change_rejects_optimizer_and_base_resume(self):
        from dataclasses import replace
        config = S1Config(vae_channels_last=False)
        old = ElasticOptimizer({'w': torch.nn.Parameter(torch.ones(2))}, config)
        new = ElasticOptimizer({'w': torch.nn.Parameter(torch.ones(2))}, replace(config, vae_channels_last=True))
        with self.assertRaises(ValueError):
            new.load_state_dict(old.state_dict())
        store = CheckpointStore(self.root / 'vae_mode', create=True)
        store.set_base({'config': config.as_dict(), 'vae_layout': {'enabled': False, 'helper_sha256': 'v1'}})
        with self.assertRaises(ValueError):
            store.set_base({'config': new.config.as_dict(), 'vae_layout': {'enabled': True, 'helper_sha256': 'v1'}})
        with self.assertRaises(TypeError):
            S1Config(vae_channels_last='true')

    def test_same_world_actual_resume_restores_master_adam_rng_sampler(self):
        config = S1Config(accumulation=32, microbatch=8)
        p = torch.nn.Parameter(torch.tensor([.25, -.5]))
        optim = ElasticOptimizer({'w': p}, config)
        stream = GlobalSampler(2053, config.seed)
        def update():
            rows = stream.next_update()
            for micro in partition_update(rows, 0, 1):
                target = torch.tensor([i / 2053 for i, _ in micro])
                loss = (p[0] * target + p[1] - .7).square().mean()
                optim.backward_samples(loss, len(micro))
            optim.step()
        for _ in range(5):
            update()
        random.seed(5)
        np.random.seed(6)
        torch.manual_seed(7)
        with patch('torch.cuda.is_available', return_value=False):
            save_distributed(self.store, optim, stream)
            expected_rng = random.random(), float(np.random.rand()), float(torch.rand(()))
            update()
            expected = {n: v.detach().clone() for n, v in optim.master.items()}
            expected_moments = {k: v.clone() for k, v in optim.optimizer.state[next(iter(optim.master.values()))].items()}
            load_distributed(self.store, optim, stream)
            actual_rng = random.random(), float(np.random.rand()), float(torch.rand(()))
            self.assertEqual(expected_rng, actual_rng)
            self.assertEqual(optim.update, 5)
            update()
        for name, value in expected.items():
            self.assertTrue(torch.equal(value, optim.master[name]))
        for key, value in expected_moments.items():
            self.assertTrue(torch.equal(value, optim.optimizer.state[next(iter(optim.master.values()))][key]))
        state = torch.load(self.store.latest() / 'state.pt', weights_only=False)
        self.assertEqual(set(state), {'optim', 'sampler', 'augmentation'})
        self.assertEqual(set(state['optim']['master']), {'w'})


class SupervisorTests(unittest.TestCase):
    def test_busy_unknown_and_owned_classification(self):
        devices = {'GPU-free': {'pids': [], 'memory': 0, 'util': 0},
                   'GPU-unknown': {'pids': [None], 'memory': 1, 'util': 0},
                   'GPU-other': {'pids': [123], 'memory': 5, 'util': 0},
                   'GPU-us': {'pids': [456, 789], 'memory': 9000, 'util': 100}}
        self.assertEqual(idle_devices(devices), ['GPU-free'])
        with patch('s1_supervisor.is_owned', side_effect=lambda pid, token, session: pid in (456, 789)):
            self.assertEqual(foreign_devices(devices, ['GPU-unknown', 'GPU-other', 'GPU-us', 'GPU-missing'], 't', 1),
                             ['GPU-unknown', 'GPU-other', 'GPU-missing'])

    def test_protected_stop_deferred_and_no_phase_entry_after_stop(self):
        with tempfile.TemporaryDirectory() as d:
            ctrl = WorkerControl(d)
            for phase in ('checkpoint', 'evaluation'):
                self.assertTrue(ctrl.phase(phase, 5))
                self.assertFalse(request_stop(d, 'foreign-process'))
                self.assertFalse((Path(d) / 'stop.json').exists())
            ctrl.phase('training', 5)
            self.assertTrue(request_stop(d, 'foreign-process'))
            self.assertFalse(ctrl.phase('checkpoint', 5))

    def test_failed_protected_phase_can_recover(self):
        with tempfile.TemporaryDirectory() as d:
            WorkerControl(d).phase('checkpoint', 5)
            self.assertTrue(request_stop(d, 'dead-rank', failed=True))

    def test_advisory_lock_excludes_peer_and_stale_file_is_harmless(self):
        with tempfile.TemporaryDirectory() as d:
            first = acquire_gpus(d, ['GPU-a'], 1)
            self.assertEqual(acquire_gpus(d, ['GPU-a'], 1), {})
            release(first)
            second = acquire_gpus(d, ['GPU-a'], 1)
            self.assertEqual(list(second), ['GPU-a'])
            release(second)

    def test_pidfd_signals_only_owned_session_not_peer(self):
        token = 'unit-test-owned-token'
        owned = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                 env=dict(os.environ, S1_ATTEMPT_TOKEN=token), start_new_session=True)
        peer = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        try:
            self.assertTrue(is_owned(owned.pid, token, owned.pid))
            # torchrun ranks have their own session, unlike launcher.pid.
            self.assertTrue(is_owned(owned.pid, token, os.getpid()))
            self.assertFalse(is_owned(peer.pid, token, owned.pid))
            self.assertFalse(is_owned(owned.pid, 'wrong', owned.pid))
            # The ownership predicate above is pure /proc and runs anywhere. Only
            # the delivery below needs pidfds, and some CPython builds lack them.
            if not PIDFD:
                self.skipTest('interpreter built without pidfd support')
            self.assertEqual(signal_owned(token, owned.pid, signal.SIGTERM), [owned.pid])
            owned.wait(timeout=10)
            self.assertIsNone(peer.poll())
            self.assertFalse(is_owned(owned.pid, token, owned.pid))
        finally:
            if owned.poll() is None:
                owned.terminate()
                owned.wait(timeout=10)
            peer.terminate()
            peer.wait(timeout=10)

    def test_missing_pidfd_support_refuses_rather_than_falling_back_to_kill(self):
        """No os.kill fallback: it would make signalling a recycled PID possible.

        `signal_owned` re-checks ownership while holding the pidfd, so the PID it
        signals cannot have been recycled in between. On a shared node that
        recycled PID can be another user's job, so an interpreter without pidfds
        is a refusal to supervise, raised at startup.
        """
        with patch('s1_supervisor.PIDFD', False):
            with self.assertRaisesRegex(RuntimeError, 'not be PID-reuse safe'):
                require_pidfd()
            with self.assertRaisesRegex(RuntimeError, 'not be PID-reuse safe'):
                signal_owned('any-token', os.getpid(), signal.SIGTERM)


if __name__ == '__main__':
    unittest.main(verbosity=2)
