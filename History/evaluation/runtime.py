"""Validated per-session target memory, independent from base policy randomness."""
import torch
from History.target_memory import ARM_INDICES, target_features, validate_target_request


class SessionMemory:
    def __init__(self, encoder, mode, k, policy_seed):
        if mode not in ('normal', 'off', 'shuffle') or k not in (10, 20, 35):
            raise ValueError('Unregistered memory mode or execution length')
        if encoder is None and mode != 'normal':
            raise ValueError('History diagnostics require a history model')
        self.encoder, self.mode, self.k = encoder, mode, k
        self.step = 0
        self.calls = self.used = 0
        self.generator = torch.Generator().manual_seed(91542 + policy_seed)

    def prepare(self, request):
        delta = request.get('_executed_since_last')
        if self.calls == 0:
            if delta != 0:
                raise ValueError('First inference must use initial observation at t=0')
        elif not isinstance(delta, int) or not 0 < delta <= self.k:
            raise ValueError('Invalid count of actually executed outer actions')
        expected = self.step + delta
        if request.get('_executed_step') != expected:
            raise ValueError('Executed-step counter does not match previous call')
        self.step = expected
        if self.encoder is None:
            return None, False
        raw = validate_target_request(request, expected, mode=self.mode, kind=self.encoder.kind)
        if raw is None:
            return None, False
        state = torch.as_tensor(request['observation.state'], dtype=torch.float32)
        current=state if self.encoder.spec['target_dim']==14 else state[list(ARM_INDICES)]
        if state.shape != (14,) or not torch.allclose(raw[0], current, atol=1e-6, rtol=0):
            raise ValueError('History current t does not equal current observation drive target')
        valid = torch.as_tensor(request['history_valid'], dtype=torch.bool) if self.encoder.spec['per_frame'] else None
        if self.mode == 'shuffle':
            raw = raw.clone()
            indices = torch.arange(10) if valid is None else valid.nonzero().flatten()
            raw[1+indices] = raw[1+indices[torch.randperm(len(indices), generator=self.generator)]]
        device = self.encoder.mean.device
        with torch.inference_mode():
            features = target_features(raw[None].to(device),kind=self.encoder.kind,
                valid=valid[None].to(device) if valid is not None else None,fk=self.encoder.fk)
            _, residual, action_residual = self.encoder(features, torch.ones(1, device=device, dtype=torch.bool),
                                       torch.zeros(1, 768, device=device),
                                       global_features=torch.as_tensor(request['history_gripper_global'],device=device)[None]
                                       if self.encoder.kind=='target_v2' else None,return_action=True)
        return (dict(state=residual,action=action_residual) if action_residual is not None else residual), True

    def acknowledge(self, used):
        self.calls += 1
        self.used += int(used)
        return dict(history_inferences=self.used, total_inferences=self.calls,
                    history_use_fraction=self.used / self.calls, history_used=bool(used),
                    history_step=self.step, history_mode=self.mode)
