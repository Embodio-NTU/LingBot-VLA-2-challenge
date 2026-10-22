"""CPU behavioral tests, including the actual patched prefix builder and DCP IO."""
import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch

import einops
import torch
from torch import nn
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_model_state_dict, set_model_state_dict, get_optimizer_state_dict, set_optimizer_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
import yaml

from .config import validate_config, validate_training_config
from .install import install
from .checkpoint import LegacyModelState, LegacyOptimizerState, load_legacy_checkpoint

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
VENDOR = ROOT / 'Competition/Code/lingbot-vla-v2'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sys.modules[__package__ + '.input_perturbation_config'] = sys.modules[__package__ + '.config']
InputPerturbation = load_module(__package__ + '.runtime', HERE / 'module.py').InputPerturbation


def config():
    return yaml.safe_load((HERE / 'default.yaml').read_text())


class ModelState(Stateful):
    def __init__(self, model): self.model = model
    def state_dict(self): return {'model': get_model_state_dict(self.model)}
    def load_state_dict(self, state): set_model_state_dict(self.model, state['model'])


class OptimizerState(Stateful):
    def __init__(self, model, optimizer): self.model, self.optimizer = model, optimizer
    def state_dict(self): return {'optim': get_optimizer_state_dict(self.model, getattr(self.optimizer, 'optimizers', self.optimizer))}
    def load_state_dict(self, state): set_optimizer_state_dict(self.model, getattr(self.optimizer, 'optimizers', self.optimizer), state['optim'])


class PerturbationTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(42)

    def test_state_gaussian_padding_grippers_and_labels(self):
        c = config(); c['state']['drop_p'] = 0
        module = InputPerturbation(c, 55, 16, 2)
        states = torch.zeros(20000, 55); states[:, 28:30] = .7
        clean = states.clone()
        result = module.perturb_state(states)
        self.assertTrue(torch.equal(states, clean))
        self.assertTrue(torch.equal(result[:, 12:], states[:, 12:]))
        self.assertAlmostEqual(result[:, :12].std().item(), .03, delta=.0003)
        self.assertAlmostEqual(result[:, :12].mean().item(), 0., delta=.0003)

    def test_state_dropout_is_whole_sample_and_learnable(self):
        module = InputPerturbation(config(), 55, 16, 2)
        module.null_state.data.fill_(.4)
        result = module.perturb_state(torch.ones(20000, 55))
        dropped = (result[:, :12] == .4).all(dim=1)
        self.assertAlmostEqual(dropped.float().mean().item(), .25, delta=.015)
        self.assertTrue(torch.all(result[dropped, 28:30] == .4))
        self.assertTrue(torch.all(result[dropped, 12:28] == 0))
        result.sum().backward()
        self.assertGreater(module.null_state.grad[0].item(), 0)

    def test_gripper_small_noise(self):
        c = config(); c['state'].update(drop_p=0, gripper_std=.005)
        result = InputPerturbation(c, 55, 16, 2).perturb_state(torch.zeros(10000, 55))
        self.assertAlmostEqual(result[:, 28:30].std().item(), .005, delta=.0002)

    def test_eval_and_disabled_are_exact_identity_without_rng_consumption(self):
        state = torch.randn(3, 55); image = torch.randn(3, 2, 20, 16); deep = [image.clone()] * 2
        for module in (InputPerturbation(config(), 55, 16, 2).eval(), InputPerturbation({}, 55, 16, 2)):
            rng = torch.get_rng_state()
            self.assertIs(module.perturb_state(state), state)
            out, ds = module.perturb_visual(image, deep, torch.ones(3, 2, dtype=torch.bool))
            self.assertIs(out, image); self.assertIs(ds, deep)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len(list(InputPerturbation({}, 55, 16, 2).parameters())), 0)

    def test_visual_mask_counts_deepstack_gradient_and_missing_views(self):
        c = config(); c['visual_noise']['enabled'] = False
        module = InputPerturbation(c, 55, 16, 2)
        image = torch.ones(32, 3, 100, 16, requires_grad=True)
        deep = [torch.full_like(image, 2., requires_grad=True), torch.full_like(image, 3., requires_grad=True)]
        valid = torch.ones(32, 3, dtype=torch.bool); valid[:, 2] = False
        out, ds = module.perturb_visual(image, deep, valid)
        masked = out.eq(0).all(dim=-1)
        counts = masked[:, :2].sum(dim=-1)
        self.assertTrue(torch.all((counts >= 10) & (counts <= 30)))
        self.assertGreater(counts[:, 0].unique().numel(), 5)
        self.assertTrue(torch.equal(counts[:, 0], counts[:, 1]))
        self.assertFalse(torch.equal(masked[:, 0], masked[:, 1]))
        for x in ds: self.assertTrue(torch.equal(x.eq(0).all(dim=-1), masked))
        self.assertTrue(torch.equal(out[:, 2], image[:, 2]))
        (out.sum() + sum(x.sum() for x in ds)).backward()
        self.assertTrue(torch.all(image.grad[masked] == 0))
        self.assertGreater(module.mask_embedding.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad.abs().sum() > 0 for p in module.deepstack_masks))

    def test_relative_noise_norm_and_zero_features(self):
        c = {'visual_noise': {'enabled': True, 'relative_std': [.075, .075]}}
        module = InputPerturbation(c, 55, 128, 2)
        image = torch.randn(4, 3, 128, 128) * 5
        deep = [image * 2, image * .2]
        out, ds = module.perturb_visual(image, deep, torch.ones(4, 3, dtype=torch.bool))
        for old, new in zip([image] + deep, [out] + ds):
            self.assertAlmostEqual(((new - old).norm() / old.norm()).item(), .075, delta=.001)
        zeros = torch.zeros_like(image)
        z, _ = module.perturb_visual(zeros, [], torch.ones(4, 3, dtype=torch.bool))
        self.assertTrue(torch.equal(zeros, z))

    def test_bfloat16_rng_replay_and_roundtrip(self):
        module = InputPerturbation(config(), 55, 32, 2)
        state = torch.randn(3, 55, dtype=torch.bfloat16)
        image = torch.randn(3, 2, 64, 32, dtype=torch.bfloat16)
        masks = torch.ones(3, 2, dtype=torch.bool)
        rng = torch.get_rng_state()
        a = module.perturb_state(state); b, _ = module.perturb_visual(image, [image] * 2, masks)
        clone = InputPerturbation(config(), 55, 32, 2); clone.load_state_dict(module.state_dict())
        torch.set_rng_state(rng)
        self.assertTrue(torch.equal(a, clone.perturb_state(state)))
        self.assertTrue(torch.equal(b, clone.perturb_visual(image, [image] * 2, masks)[0]))
        self.assertEqual(a.dtype, state.dtype); self.assertEqual(b.dtype, image.dtype)
        self.assertTrue(torch.isfinite(b).all())

    def test_compile_fullgraph(self):
        module = InputPerturbation(config(), 55, 16, 2)
        state_fn = torch.compile(module.perturb_state, backend='aot_eager', fullgraph=True)
        vision_fn = torch.compile(module.perturb_visual, backend='aot_eager', fullgraph=True)
        result = state_fn(torch.ones(3, 55))
        image = torch.ones(3, 2, 64, 16, requires_grad=True)
        out, ds = vision_fn(image, [image, image], torch.ones(3, 2, dtype=torch.bool))
        (result.sum() + out.sum() + sum(x.sum() for x in ds)).backward()
        self.assertIsNotNone(module.mask_embedding.grad)

    def test_validation(self):
        for mutate in [lambda c: c['state'].update(drop_p=-1),
                       lambda c: c['visual_mask'].update(ratio=[.3, .1]),
                       lambda c: c['visual_noise'].update(relative_std=[0, float('nan')]),
                       lambda c: c['state'].update(gripper_indices=[0]),
                       lambda c: c.update(typo={})]:
            c = config(); mutate(c)
            with self.assertRaises(ValueError): validate_config(c, 55)
        cfg = yaml.safe_load((ROOT / 'Training/configs/finetune_v6.yaml').read_text())
        cfg['train']['input_perturbation'] = config()
        validate_training_config(cfg)
        cfg['data']['joints'] = [str(x) for x in cfg['data']['joints']]
        validate_training_config(cfg)  # The upstream CLI parser produces strings.
        cfg['data']['aug']['state_noise']['enabled'] = True
        with self.assertRaises(ValueError): validate_training_config(cfg)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.tmp.name)
        for rel in ['lingbotvla/models/vla/lingbot_vla/configuration_lingbot_vla.py',
                    'lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py',
                    'lingbotvla/models/module_utils.py']:
            dst = cls.source / rel; dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(VENDOR / rel, dst)
        (cls.source / 'lingbotvla/checkpoint').mkdir()
        install(cls.source)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_patched_sources_parse_and_fail_on_reinstall(self):
        for path in self.source.rglob('*.py'): ast.parse(path.read_text())
        with self.assertRaises(ValueError): install(self.source)

    def test_real_prefix_positions_language_special_tokens_and_deepstack(self):
        # Execute the actual installed method without loading 6B weights or CUDA.
        path = self.source / 'lingbotvla/models/vla/lingbot_vla/modeling_lingbot_vla_v2.py'
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FlowMatchingV2')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'embed_prefix')
        namespace = {'torch': torch, 'einops': einops}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
        cfg = SimpleNamespace(image_token_id=99, vision_start_token_id=98, vision_end_token_id=97)
        class Vision:
            qwenvl = SimpleNamespace(config=cfg)
            def embed_image(self, images, grid):
                x = torch.ones(images.shape[0], 20, 8)
                return x, [x * 2, x * 3]
            def embed_special_token(self, token, batch, cameras, device, dtype):
                return torch.full((batch, cameras, 1, 8), float(token), device=device, dtype=dtype)
            def embed_language_tokens(self, tokens): return tokens[..., None].expand(-1, -1, 8).float()
            def build_prefix_position_ids(self, ids, masks, **kwargs):
                # Stable positions incorporating token identity and grid order.
                return torch.stack([ids, masks.cumsum(-1), ids.cumsum(-1)])
        perturbation = InputPerturbation(config(), 55, 8, 2)
        obj = SimpleNamespace(qwenvl_with_expert=Vision(), input_perturbation=perturbation,
                              config=SimpleNamespace(vlm_causal=True), use_depth_align=False)
        images = torch.zeros(2, 3, 20, 8)
        masks = torch.tensor([[True, True, False], [True, True, True]])
        lang = torch.tensor([[4, 5, 6], [7, 8, 9]]); lang_mask = torch.ones_like(lang, dtype=torch.bool)
        grid = torch.tensor([1, 8, 10]).expand(2, 3, 3)
        fn = namespace['embed_prefix']
        perturbation.eval(); clean = fn(obj, images, masks, lang, lang_mask, grid)
        perturbation.train(); dirty = fn(obj, images, masks, lang, lang_mask, grid)
        for i in (1, 2, 3, 4): self.assertTrue(torch.equal(clean[i], dirty[i]))
        self.assertEqual(clean[0].shape, dirty[0].shape)
        self.assertTrue(torch.equal(clean[0][:, -3:], dirty[0][:, -3:]))
        for position in [0, 21, 22, 43, 44, 65]:
            self.assertTrue(torch.equal(clean[0][:, position], dirty[0][:, position]))
        self.assertFalse(torch.equal(clean[0], dirty[0]))
        masked = dirty[0][dirty[4]].eq(0).all(-1)
        self.assertTrue(masked.any())
        for features in dirty[5]: self.assertTrue(torch.equal(features.eq(0).all(-1), masked))
        # Exercise the actual prefix entry with a mixed clean/perturbed batch.
        gates = torch.tensor([[False, False, False, False, False], [True, False, False, True, True]])
        mixed = fn(obj, images, masks, lang, lang_mask, grid, input_perturbation_gates=gates)
        self.assertTrue(torch.equal(mixed[0][0], clean[0][0]))
        self.assertFalse(torch.equal(mixed[0][1], clean[0][1]))
        for i in (1, 2, 3, 4): self.assertTrue(torch.equal(clean[i], mixed[i]))

    def test_prepare_end_to_end(self):
        from Training.prepare import prepare
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for _, task in (row.split() for row in (ROOT / 'Training/data/train_clean.txt').read_text().splitlines()):
                meta = root / 'data' / task / 'meta'; meta.mkdir(parents=True)
                (meta / 'info.json').write_text('{}')
            env = {key: str(root) for key in ('MODEL_PATH', 'TOKENIZER_PATH', 'MOGE_PATH', 'RAW_DATA')}
            env['PROCESSED_DATA'] = str(root / 'data')
            args = SimpleNamespace(profile='finetune_v6', run_dir=str(root / 'run'), task_list=None,
                                   resume_step=0, stop_step=1, input_perturbation=str(HERE / 'default.yaml'),
                                   initialize_input_perturbation=False)
            with patch.dict('os.environ', env): prepare(args)
            resolved = yaml.safe_load((root / 'run/config.yaml').read_text())
            self.assertEqual(resolved['train']['input_perturbation'], config())
            self.assertEqual(resolved['train']['scheduler_steps'], 50000)
            self.assertTrue((root / 'run/source/lingbotvla/checkpoint/input_perturbation.py').is_file())


class CheckpointTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(42)

    def fixture(self, extra=False):
        model = nn.Module(); model.base = nn.Linear(3, 3)
        if extra: model.input_perturbation = InputPerturbation(config(), 55, 3, 2)
        # Match the base/expert group pattern, with new vectors in base group.
        groups = [{'params': [model.base.weight], 'lr': .01},
                  {'params': [model.base.bias] + (list(model.input_perturbation.parameters()) if extra else []), 'lr': .02}]
        return model, torch.optim.AdamW(groups)

    def test_legacy_migration_optimizer_moments_new_save_and_strict_resume(self):
        old, optimizer = self.fixture()
        old.base(torch.ones(4, 3)).square().sum().backward(); optimizer.step(); optimizer.zero_grad()
        old_state = deepcopy(OptimizerState(old, optimizer).state_dict())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            dcp.save({'state': ModelState(old)}, checkpoint_id=path / 'model')
            dcp.save({'state': OptimizerState(old, optimizer)}, checkpoint_id=path / 'optimizer')
            new, opt = self.fixture(True)
            names = {n for n, _ in new.named_parameters() if n.startswith('input_perturbation.')}
            dcp.load({'state': LegacyModelState(ModelState(new), names)}, checkpoint_id=path / 'model')
            dcp.load({'state': LegacyOptimizerState(OptimizerState(new, opt), names)}, checkpoint_id=path / 'optimizer')
            self.assertTrue(torch.equal(new.base.weight, old.base.weight))
            self.assertTrue(torch.equal(new.base.bias, old.base.bias))
            loaded = OptimizerState(new, opt).state_dict()['optim']
            for name in ('base.weight', 'base.bias'):
                for key, value in old_state['optim']['state'][name].items():
                    self.assertTrue(torch.equal(value, loaded['state'][name][key]))
            for name in names:
                self.assertEqual(float(loaded['state'][name]['step']), 0)
            self.assertEqual([g['lr'] for g in opt.param_groups], [.01, .02])
            loss = new.base(torch.ones(4, 3)).sum() + sum(p.sum() for p in new.input_perturbation.parameters())
            loss.backward(); opt.step(); opt.zero_grad()
            dcp.save({'state': ModelState(new)}, checkpoint_id=path / 'new-model')
            dcp.save({'state': OptimizerState(new, opt)}, checkpoint_id=path / 'new-optimizer')
            clone, clone_opt = self.fixture(True)
            dcp.load({'state': ModelState(clone)}, checkpoint_id=path / 'new-model')
            dcp.load({'state': OptimizerState(clone, clone_opt)}, checkpoint_id=path / 'new-optimizer')
            for name, p in new.named_parameters(): self.assertTrue(torch.equal(p, dict(clone.named_parameters())[name]))
            for name, values in OptimizerState(new, opt).state_dict()['optim']['state'].items():
                for key, value in values.items():
                    self.assertTrue(torch.equal(value, OptimizerState(clone, clone_opt).state_dict()['optim']['state'][name][key]))

    def test_optimizer_order_mismatch_rejected(self):
        model, optimizer = self.fixture(True)
        names = {n for n, _ in model.named_parameters() if n.startswith('input_perturbation.')}
        wrapper = LegacyOptimizerState(OptimizerState(model, optimizer), names)
        state = wrapper.state_dict()
        state['optim']['param_groups'][0]['params'] = ['base.bias']
        with self.assertRaises(ValueError): wrapper.load_state_dict(state)

    def test_full_legacy_loader_with_muon_adamw_and_metadata_guard(self):
        muon = load_module(__package__ + '.vendor_muon', VENDOR / 'lingbotvla/optim/muon.py')
        def optimizers(model):
            return SimpleNamespace(optimizers=[
                muon.DistributedMuon([model.base.weight], lr=.01),
                torch.optim.AdamW([p for n, p in model.named_parameters() if n != 'base.weight'], lr=.02),
            ])
        old, _ = self.fixture(); old_opt = optimizers(old)
        old.base(torch.ones(4, 3)).sum().backward()
        for opt in old_opt.optimizers: opt.step(); opt.zero_grad()
        original = deepcopy(OptimizerState(old, old_opt).state_dict())
        fake_checkpointer = ModuleType(__package__ + '.checkpointer')
        fake_checkpointer.ModelState = ModelState; fake_checkpointer.OptimizerState = OptimizerState
        aliases = {__package__ + '.checkpointer': fake_checkpointer,
                   'Training.models.vla.lingbot_vla.input_perturbation': sys.modules[__package__ + '.runtime']}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, aliases):
            path = Path(tmp)
            dcp.save({'state': ModelState(old)}, checkpoint_id=path / 'model')
            dcp.save({'state': OptimizerState(old, old_opt)}, checkpoint_id=path / 'optimizer')
            (path / 'extra_state').mkdir()
            torch.save({'global_step': 8000, 'torch_rng_state': torch.get_rng_state()},
                       path / 'extra_state/extra_state_rank_0.pt')
            new, _ = self.fixture(True); opt = optimizers(new)
            state = {'model': new, 'optimizer': opt, 'extra_state': {}}
            load_legacy_checkpoint(path, state)
            self.assertEqual(state['extra_state']['global_step'], 8000)
            restored = OptimizerState(new, opt).state_dict()['optim']
            for name, values in original['optim']['state'].items():
                for key, value in values.items(): self.assertTrue(torch.equal(value, restored['state'][name][key]))
            # A missing unrelated base parameter must fail before DCP loading.
            new.unrelated = nn.Parameter(torch.ones(2))
            with self.assertRaisesRegex(ValueError, 'beyond the new'): load_legacy_checkpoint(path, state)

    def test_missing_existing_optimizer_moment_fails_strictly(self):
        old, opt = self.fixture()
        broken = OptimizerState(old, opt).state_dict()
        del broken['optim']['state']['base.weight']['exp_avg']
        with tempfile.TemporaryDirectory() as tmp:
            dcp.save({'state': broken}, checkpoint_id=tmp)
            model, optimizer = self.fixture(True)
            names = {n for n, _ in model.named_parameters() if n.startswith('input_perturbation.')}
            wrapper = LegacyOptimizerState(OptimizerState(model, optimizer), names)
            with self.assertRaises(dcp.CheckpointException):
                dcp.load({'state': wrapper}, checkpoint_id=tmp)


if __name__ == '__main__': unittest.main()
