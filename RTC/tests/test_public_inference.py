import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from RTC.__main__ import main, parser, prepare
from RTC.client import ChunkClient
from RTC.config import InferenceOptions
from RTC.runtime import Sessions


class Transport:
    def __init__(self):
        self.requests = []
        self.block_id = 0
        self.corrupt = False

    def infer(self, request):
        self.requests.append(request)
        if request.get('reset') or request.get('_close_session'):
            return {}
        self.block_id += 1
        block = np.full((50, 14), self.block_id, dtype=np.float32)
        digest = hashlib.sha256(block.tobytes()).hexdigest()
        return dict(action=block, _block=dict(block_id=self.block_id,
            norm_sha256='norm', sent_sha256='bad' if self.corrupt else digest))


class ClientTests(unittest.TestCase):
    def test_default_mode_actual_execution_and_reset(self):
        transport = Transport()
        client = ChunkClient(transport)
        with client:
            self.assertEqual(transport.requests[-1]['condition'], 'combined')
            block = client.predict({'state': 'observation'})
            self.assertEqual(block.shape, (35, 14))
            client.predict({'state': 'next'}, executed=17)
            self.assertEqual(transport.requests[-1]['_feedback']['executed'], 17)
            self.assertEqual(transport.requests[-1]['_feedback']['block_id'], 1)
        self.assertTrue(transport.requests[-1]['_close_session'])
        self.assertIsNone(client.pending)
        with client:
            client.predict({})
            self.assertNotIn('_feedback', transport.requests[-1])

    def test_rtc_override_invalid_feedback_and_corruption(self):
        transport = Transport()
        client = ChunkClient(transport, mode='rtc', k=20)
        client.reset()
        self.assertEqual(transport.requests[-1]['condition'], 'rtc')
        for bad in (0, True, 1):
            with self.assertRaises(ValueError):
                client.predict({}, executed=bad)
        client.predict({})
        for bad in (None, 0, 21, True):
            with self.assertRaises(ValueError):
                client.predict({}, executed=bad)
        transport.corrupt = True
        with self.assertRaisesRegex(ValueError, 'server cache'):
            client.predict({}, executed=20)
        self.assertFalse(client.active)
        self.assertIsNone(client.pending)
        with self.assertRaises(ValueError):
            client.predict({})

    def test_runtime_default_and_explicit_conditions_without_model_call(self):
        import torch
        from types import SimpleNamespace
        for default in ('combined', 'rtc'):
            sessions = Sessions.__new__(Sessions)
            sessions.sessions = {}
            sessions.default_condition = default
            sessions.codec = SimpleNamespace()
            sessions.infer(dict(_eval_session='a', reset=True, robo_name='robotwin', policy_seed=0))
            self.assertEqual(sessions.sessions['a']['condition'], default)
            sessions.infer(dict(_eval_session='b', reset=True, robo_name='robotwin', policy_seed=0,
                                condition='original'))
            self.assertEqual(sessions.sessions['b']['condition'], 'original')
            self.assertIsInstance(sessions.sessions['b']['generator'], torch.Generator)


class EntryTests(unittest.TestCase):
    def fixture(self, root):
        paths = {}
        for name in ('source','model_env','deployment','tokenizer','cuda','sim_install','seed_root'):
            path = root/name
            path.mkdir()
            paths[name] = str(path)
        python = root/'model_env/bin/python'
        python.parent.mkdir()
        python.symlink_to(sys.executable)
        manifest = root/'seed_root/valid_seeds.json'
        manifest.write_text(json.dumps(dict(seeds={s:{'task':[3,7,11]} for s in ('clean','randomized')})))
        for setting in ('clean','randomized'):
            directory = root/'seed_root/cases'/setting/'task'
            directory.mkdir(parents=True)
            for seed in (3,7,11):
                (directory/f'{seed:03d}.json').write_text('{"status":"valid"}')
        paths['seed_manifest_sha256'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        config = root/'paths.json'
        config.write_text(json.dumps(paths))
        return ['--paths', str(config), '--output', str(root/'run'), '--tasks', 'task', '--gpus', '1']

    def test_frozen_seed_slice_default_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = parser().parse_args(self.fixture(Path(tmp))+[
                '--episodes','2','--start-index','1','--setting','clean','--prepare-only'])
            output, jobs = prepare(args)
            self.assertEqual({job['seed'] for job in jobs}, {7,11})
            self.assertTrue(all(job['condition']=='combined' and job['k']==35 for job in jobs))
            self.assertTrue(all(job['setting']=='clean' for job in jobs))
            before = (output/'jobs.json').read_bytes()
            self.assertTrue((output/'RTC/sampler.py').exists())
            self.assertFalse((output/'RTC/paths.json').exists())
            with self.assertRaises(FileExistsError):
                prepare(args)
            self.assertEqual(before, (output/'jobs.json').read_bytes())

    def test_invalid_hash_and_settings_fail_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = parser().parse_args(self.fixture(root)+['--episodes','1'])
            config = json.loads((root/'paths.json').read_text())
            config['seed_manifest_sha256'] = 'bad'
            (root/'paths.json').write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                prepare(args)
            self.assertFalse((root/'run').exists())
        for kwargs in ({'k':True}, {'k':51}, {'d':16}, {'beta':float('nan')}, {'mode':'unknown'}):
            with self.assertRaises(ValueError):
                InferenceOptions(**kwargs)

    def test_launch_uses_snapshot_and_real_reporting_subcommands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = ['RTC', *self.fixture(root), '--episodes','1','--mode','rtc']
            with patch('sys.argv',argv), patch('RTC.__main__.subprocess.run') as run:
                main()
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual(len(commands), 3)
            self.assertIn('RTC.node_worker', commands[0])
            self.assertEqual(commands[1][4], 'export')
            self.assertEqual(commands[2][4], 'summarize')
            self.assertEqual(run.call_args_list[0].kwargs['env']['PYTHONPATH'], str(root/'run'))
            self.assertTrue(all(job['condition']=='rtc' for job in json.loads((root/'run/jobs.json').read_text())))


if __name__ == '__main__':
    unittest.main()
