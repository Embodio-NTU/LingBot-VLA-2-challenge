"""Shared clean branch, conditional independence, and installed data/model wiring."""
import ast
from collections import Counter
from copy import deepcopy
import itertools
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.data._utils.collate import default_collate
import yaml

from . import gating
from .config import validate_training_config
from .install import install, install_dataset_gates
from .test_input_perturbation import InputPerturbation, ROOT, VENDOR


def config():
    return yaml.safe_load((ROOT / 'Training/configs/finetune_hard_p1p2_v6.yaml').read_text())


class MixtureTests(unittest.TestCase):
    def test_distribution_independence_and_replay(self):
        mixture = config()['data']['aug']['mixture']
        gates = torch.tensor([gating.sample_gates(mixture, 42, 0, i) for i in range(100000)])
        self.assertAlmostEqual(gates[:, 0].float().mean().item(), .5, delta=.006)
        self.assertFalse(gates[~gates[:, 0]].any())
        conditional = gates[gates[:, 0], 1:].float()
        probabilities = [.7, .7, .7, .3]
        for i, p in enumerate(probabilities):
            self.assertAlmostEqual(conditional[:, i].mean().item(), p, delta=.008)
            for j in range(i):
                self.assertAlmostEqual((conditional[:, i] * conditional[:, j]).mean().item(), p * probabilities[j], delta=.008)
        self.assertEqual(len(Counter(map(tuple, conditional.tolist()))), 16)
        for i in (0, 5, 91):
            self.assertEqual(tuple(gates[i].tolist()), gating.sample_gates(mixture, 42, 0, i))
        changed = dict(mixture, v6_p=0.)
        self.assertEqual([gating.sample_gates(mixture, 42, 0, i)[2:] for i in range(100)],
                         [gating.sample_gates(changed, 42, 0, i)[2:] for i in range(100)])
        self.assertNotEqual(gates[:100].tolist(), [list(gating.sample_gates(mixture, 42, 1, i)) for i in range(100)])

    def test_exact_clean_and_all_combinations_compile(self):
        torch.manual_seed(42)
        opts = config()['train']['input_perturbation']
        module = InputPerturbation(opts, 55, 16, 2)
        # Include inconsistent clean flags: the outer clean gate must dominate.
        gates = torch.tensor([(False, True, True, True, True)] + [(True,) + flags for flags in itertools.product((False, True), repeat=4)])
        state = torch.ones(len(gates), 55)
        image = torch.ones(len(gates), 2, 100, 16, requires_grad=True)
        deep = [image * 2, image * 3]
        state_fn = torch.compile(module.perturb_state, backend='aot_eager', fullgraph=True)
        visual_fn = torch.compile(module.perturb_visual, backend='aot_eager', fullgraph=True)
        result = state_fn(state, gates)
        out, ds = visual_fn(image, deep, torch.ones(len(gates), 2, dtype=torch.bool), gates)
        a = gates[:, 0] & gates[:, 2]
        b = gates[:, 0] & gates[:, 3]
        c = gates[:, 0] & gates[:, 4]
        self.assertTrue(torch.equal(result[~a], state[~a]))
        self.assertTrue(torch.all((result[a] != state[a]).any(-1)))
        for before, after in zip([image] + deep, [out] + ds):
            self.assertTrue(torch.equal(before[~(b | c)], after[~(b | c)]))
        masked = out.eq(0).all(-1)
        self.assertFalse(masked[~b].any())
        self.assertTrue(torch.all((masked[b].sum(-1) >= 10) & (masked[b].sum(-1) <= 30)))
        for x in ds: self.assertTrue(torch.equal(masked, x.eq(0).all(-1)))
        (result.sum() + out.sum() + sum(x.sum() for x in ds)).backward()
        self.assertGreater(module.mask_embedding.grad.abs().sum().item(), 0)
        with self.assertRaisesRegex(ValueError, 'Missing shared'): module.perturb_state(state)
        module.eval()
        self.assertIs(module.perturb_state(state), state)
        self.assertIs(module.perturb_visual(image, deep, torch.ones(len(gates), 2))[0], image)

    def test_a_conditional_dropout_and_noise_strength(self):
        torch.manual_seed(17)
        opts = config()['train']['input_perturbation']
        module = InputPerturbation(opts, 55, 8, 2)
        state = torch.zeros(20000, 55); state[:, 28:30] = .7
        module.null_state.data.fill_(.4)
        gates = torch.tensor([[True, False, True, False, False]]).expand(len(state), -1)
        out = module.perturb_state(state, gates)
        dropped = (out[:, :12] == .4).all(-1)
        self.assertAlmostEqual(dropped.float().mean().item(), .25, delta=.015)
        self.assertAlmostEqual(out[~dropped, :12].std().item(), .03, delta=.0004)
        self.assertTrue(torch.equal(out[~dropped, 28:30], state[~dropped, 28:30]))

    def test_invalid_mixture_rejected(self):
        validate_training_config(config())
        for change in [lambda c: c['data']['aug'].update(sample_p=.5),
                       lambda c: c['data'].update(image_augment=True),
                       lambda c: c['train']['input_perturbation'].update(require_sample_gates=False),
                       lambda c: c['data']['aug']['mixture'].update(v6_p=float('nan')),
                       lambda c: c['train']['input_perturbation']['state'].update(enabled=False)]:
            cfg = config(); change(cfg)
            with self.assertRaises(ValueError): validate_training_config(cfg)


class InstalledMixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name) / 'source'
        shutil.copytree(VENDOR, cls.source, ignore=shutil.ignore_patterns('.git', '__pycache__'))
        subprocess.run(['patch', '--batch', '-p1', '-i', str(ROOT / 'Augmentation/integration.patch')],
                       cwd=cls.source, check=True, capture_output=True)
        install(cls.source); install_dataset_gates(cls.source)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def method(self, relative, classname, methodname, namespace):
        path = self.source / relative
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == classname)
        method = deepcopy(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == methodname))
        method.returns = None
        for arg in method.args.args: arg.annotation = None
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        return namespace[methodname]

    def test_real_dataset_and_collator_share_gate(self):
        from Augmentation.V6 import augment
        ns = {'torch': torch, '__package__': __package__}
        fn = self.method('lingbotvla/data/vla_data/base_dataset.py', 'VLADataset', 'getitem', ns)
        labels = torch.ones(4, 55)
        child = SimpleNamespace(dataset=[{'episode_index': 0}] * 1000, check_lerobot_item=lambda x: x,
            use_future_image=False, aug_config=config()['data']['aug'], aug_clock=torch.tensor([42, 0]),
            aug_offset=19, aug_repo='/fixture', aug_index={('/fixture', 0): (['test'], '', 'fixture')},
            feature_transform=SimpleNamespace(apply=lambda raw, aug_context=None: {'v6_active': aug_context is not None, 'actions': labels}),
            transform=None)
        with patch.dict(sys.modules, {__package__ + '.input_gates': gating, __package__ + '.augment': augment}):
            rows = [fn(child, i) for i in range(1000)]
        collate = self.method('lingbotvla/data/multimodal/data_collator.py', 'VLADataCollatorWithPacking', '__call__',
                              {'torch': torch, 'default_collate': default_collate})
        batch = collate(SimpleNamespace(state_features=['actions']), rows)
        gates = batch['input_perturbation_gates']
        self.assertEqual(gates.shape, (1000, 5))
        self.assertEqual(gates.dtype, torch.bool)
        self.assertTrue(torch.equal(batch['v6_active'], gates[:, 1]))
        self.assertTrue(torch.equal(batch['actions'], labels.expand(1000, -1, -1)))
        self.assertFalse(gates[~gates[:, 0]].any())
        self.assertEqual(gates[0].tolist(), list(gating.sample_gates(child.aug_config['mixture'], 42, 0, 19)))

    def test_policy_and_flow_forward_pass_shared_tensor(self):
        class StopAfterGate(Exception): pass
        gates = torch.tensor([[True, False, True, False, True]])
        def policy_model(*args, **kwargs):
            self.assertIs(kwargs['input_perturbation_gates'], gates)
            raise StopAfterGate
        relative = 'lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py'
        tree = ast.parse((self.source / relative).read_text())
        policy_name = next(n.name for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith('Policy'))
        policy = self.method(relative, policy_name, 'forward', {'torch': torch})
        obj = SimpleNamespace(config=SimpleNamespace(loss_type='fm'), model=SimpleNamespace(forward=policy_model))
        with self.assertRaises(StopAfterGate):
            policy(obj, None, None, None, None, None, None, input_perturbation_gates=gates)
        def prefix(*args, **kwargs):
            self.assertIs(kwargs['input_perturbation_gates'], gates)
            return (None,) * 6
        def state_gate(state, supplied):
            self.assertIs(supplied, gates)
            raise StopAfterGate
        flow = self.method(relative, 'FlowMatchingV2', 'forward', {'torch': torch})
        obj = SimpleNamespace(embed_prefix=prefix, input_perturbation=SimpleNamespace(perturb_state=state_gate))
        with self.assertRaises(StopAfterGate):
            flow(obj, None, None, None, None, torch.ones(1, 55), torch.ones(1, 4, 55),
                 noise=torch.zeros(1, 4, 55), time=torch.ones(1), input_perturbation_gates=gates)


if __name__ == '__main__': unittest.main()
