"""CPU fault injection for SFT checkpoint transactions and ownership protection."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid
import torch
from sft_checkpoint import CheckpointStore, atomic_json
from sft_supervisor import (WorkerControl,acquire_gpus,foreign_devices,idle_devices,
                            is_owned,release,request_stop,signal_owned)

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
            self.store.write(pending,f'rng_{rank}.pt',{'rank':rank})
            self.store.write(pending,f'optim_{rank}.pt',{'rank':rank})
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
        with patch('sft_checkpoint.os.rename', side_effect=OSError('injected crash before rename')):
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
        with patch('sft_checkpoint.atomic_json', side_effect=crash):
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

    def test_restart_hashes_selected_checkpoint_not_all_permanent_payloads(self):
        old=self.save(0);self.save(100);new=self.save(105)
        fresh=CheckpointStore(self.store.root)
        from sft_checkpoint import sha256
        with patch('sft_checkpoint.sha256',wraps=sha256) as calls:
            self.assertEqual(fresh.latest(),new)
        hashed={Path(call.args[0]) for call in calls.call_args_list}
        self.assertIn(new/'optim_0.pt',hashed)
        self.assertNotIn(old/'optim_0.pt',hashed)

    def test_corrupt_hundred_does_not_release_25_milestone(self):
        self.save(0);quarter=self.save(25);hundred=self.save(100);self.save(105)
        path=hundred/'optim_0.pt';content=bytearray(path.read_bytes());content[-1]^=1;path.write_bytes(content)
        self.store.prune()
        self.assertTrue(quarter.exists())
        self.assertTrue(hundred.exists())


class SupervisorTests(unittest.TestCase):
    def test_busy_unknown_and_owned_classification(self):
        devices = {'GPU-free': {'pids': [], 'memory': 0, 'util': 0},
                   'GPU-unknown': {'pids': [None], 'memory': 1, 'util': 0},
                   'GPU-other': {'pids': [123], 'memory': 5, 'util': 0},
                   'GPU-us': {'pids': [456, 789], 'memory': 9000, 'util': 100}}
        self.assertEqual(idle_devices(devices), ['GPU-free'])
        with patch('sft_supervisor.is_owned', side_effect=lambda pid, token, session: pid in (456, 789)):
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
        token = 'sft-unit-test-'+uuid.uuid4().hex
        owned = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],
                                 env=dict(os.environ, S1_ATTEMPT_TOKEN=token), start_new_session=True)
        peer = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        try:
            self.assertTrue(is_owned(owned.pid, token, owned.pid))
            # torchrun ranks have their own session, unlike launcher.pid.
            self.assertTrue(is_owned(owned.pid, token, os.getpid()))
            self.assertFalse(is_owned(peer.pid, token, owned.pid))
            self.assertFalse(is_owned(owned.pid, 'wrong', owned.pid))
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


if __name__ == '__main__':
    unittest.main(verbosity=2)
