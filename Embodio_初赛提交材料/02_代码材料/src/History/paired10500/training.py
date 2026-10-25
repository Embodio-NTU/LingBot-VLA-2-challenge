"""10500 paired history experiment with strict independent optimizer state."""
import copy
import json
from pathlib import Path

import torch

from History.perturbations import perturb_history
from History.target_memory import target_features
from History.training import HistoryTraining
from .schedule import SharedSchedule, history_learning_rate


class PairedTraining(HistoryTraining):
    def __init__(self, args):
        if args.paired10500_arm not in ('history', 'control', 'strong_history'):
            raise ValueError('Unknown paired10500 arm')
        runtime_args = copy.copy(args)
        if args.paired10500_arm == 'control':
            runtime_args.history_sidecars = ''
        super().__init__(runtime_args)
        self.arm = args.paired10500_arm
        self.schedule = SharedSchedule('cuda', self.rank)
        self.schedule_metrics = []
        self.schedule_log = Path(args.output_dir) / f'paired_rank{self.rank}.jsonl'
        self.schedule_log.parent.mkdir(parents=True, exist_ok=True)

    def prepare(self, batch):
        plan = self.schedule.sample(batch['input_perturbation_gates'], batch['state'], self.updates + 1,
                                    batch.pop('paired_global_clean', None))
        batch['paired_state_noise'] = plan['noise']
        batch['paired_state_drop'] = plan['state_drop']
        raw = batch.pop('history_raw').float()
        valid = batch.pop('history_valid').bool()
        dense = batch.pop('history_dense').float()
        steps = batch.pop('history_step').long()
        grippers = batch.pop('history_gripper_sequence').float()
        globals_value = batch.pop('history_gripper_global').float()
        metrics = dict(samples=len(raw), global_clean=int(plan['clean'].sum()),
            history_drop=int(plan['history_drop'].sum()), state_noise=int(plan['noise_active'].sum()),
            state_drop_requested=int(plan['drop_requested'].sum()), state_drop=int(plan['state_drop'].sum()),
            ramp=plan['strength'])
        visual_metrics = batch.pop('paired_visual_metrics', None)
        if visual_metrics is not None:
            metrics['visual_sums'] = dict(zip(('image_branch', 'rectangle_requested_cameras',
                'rectangles_applied', 'protected_fraction_sum', 'processed_cameras'),
                visual_metrics.sum(0).tolist()))
        self.schedule_metrics.append(metrics)
        if not self.enabled:
            return
        eligible = valid.sum(-1) >= 2
        keep = eligible & ~plan['history_drop']
        features = torch.zeros(len(raw), 10, self.spec['input_dim'], device=raw.device)
        clean_history = keep & plan['clean']
        if clean_history.any():
            features[clean_history] = target_features(raw[clean_history], valid=valid[clean_history],
                kind=self.kind, fk=self.encoder.fk)
        perturbed = keep & ~plan['clean']
        if perturbed.any():
            strength = plan['strength']
            augmented, active, events, details = perturb_history(dense[perturbed], steps[perturbed],
                self.streams, self.encoder.fk, grippers[perturbed], strength=strength,
                scale_probability=.4*strength, frame_drop_probability=.1*strength,
                oscillation_probability=.25*strength, pause_probability=.15*strength)
            features[perturbed] = augmented
            globals_value[perturbed] = details['global_features']
            keep[perturbed.nonzero().flatten()] = active
            metrics['history_events'] = events
        zero = torch.zeros(len(raw), 768, device=raw.device)
        _, state_residual, action_residual = self.encoder(features, keep, zero,
            global_features=globals_value, return_action=True)
        batch.update(state_residual=state_residual, action_residual=action_residual, history_active=keep)
        self.micro_metrics.append(dict(valid=float(eligible.float().mean()), used=float(keep.float().mean()),
                                       augmentation=metrics))

    def learning_rate(self, base_lr):
        return history_learning_rate(self.updates)

    def step(self, base_lr, global_step):
        if self.enabled:
            super().step(base_lr, global_step)
        else:
            self.updates += 1
        with self.schedule_log.open('a') as stream:
            stream.write(json.dumps(dict(step=global_step, updates=self.updates, arm=self.arm,
                micro_batches=self.schedule_metrics)) + '\n')
        self.schedule_metrics = []

    def state_dict(self):
        history = super().state_dict()
        if history is not None:
            history.update(bounded_gates=True, bootstrap_step=10500,
                injection_version='dual_bounded_fp32_v1', perturbation_version=3)
        return dict(version=1, arm=self.arm, updates=self.updates, shared_rng=self.schedule.state_dict(),
            history=history, policy='visual10500_unramped_global_clean_subset_v1')

    def load(self, extra, step):
        saved = extra.get('history')
        if step == 10500 and saved is None:
            return
        if not saved or saved.get('version') != 1 or saved.get('arm') != self.arm:
            raise ValueError('Paired history/control resume contract mismatch')
        if saved['updates'] != step - 10500 or saved['policy'] != self.state_dict()['policy']:
            raise ValueError('Paired schedule step/policy mismatch')
        if self.enabled:
            state = saved['history']
            if state['normalization_sha256'] != self.norm_hash or state['kind'] != 'target_v2':
                raise ValueError('History normalization mismatch')
            self.encoder.load_state_dict(state['encoder'], strict=True)
            self.optimizer.load_state_dict(state['optimizer'])
            self.generator.set_state(state['generator'].cpu())
            for name, generator in self.streams.items():
                generator.set_state(state['augmentation_rng'][name].cpu())
        elif saved['history'] is not None:
            raise ValueError('Control contains unexpected history weights')
        self.updates = saved['updates']
        self.schedule.load_state_dict(saved['shared_rng'])
        from History.state_audit import assert_same
        digest = assert_same(saved, self.state_dict(), 'paired10500')
        print(f'STRICT_PAIRED_CONTENT_RESTORED rank={self.rank} sha256={digest}', flush=True)
