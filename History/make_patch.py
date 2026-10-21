#!/usr/bin/env python3
"""Generate the minimal residual interface patch; never edits vendored sources."""
from pathlib import Path
import difflib

ROOT=Path(__file__).resolve().parent.parent
prefix='lingbotvla/models/vla/lingbot_vla/'
files={name:(ROOT/'Competition/Code/lingbot-vla-v2'/prefix/name).read_text() for name in ['modeling_lingbot_vla.py','modeling_lingbot_vla_v2.py']}


def replace_once(s,old,new):
    if s.count(old)!=1: raise ValueError(f'Expected exactly one anchor: {old[:100]} (found {s.count(old)})')
    return s.replace(old,new,1)


base=files['modeling_lingbot_vla.py']
base=replace_once(base,'def embed_suffix(self, state, noisy_actions, timestep):','def embed_suffix(self, state, noisy_actions, timestep, state_residual=None, action_residual=None, history_active=None):')
anchor='        state_emb = self._fp32_linear(self.state_proj, state) if _fp32 else self.state_proj(state)\n'
base=replace_once(base,anchor,anchor+'''        self._history_injection_metrics = {}
        if state_residual is not None:
            if state_residual.shape != state_emb.shape:
                raise ValueError("History residual must match the state projection shape")
            from History.metrics import add_residual_fp32, residual_metrics
            if self.training:
                metrics = residual_metrics(state_residual, state_emb, history_active)
                self._history_injection_metrics.update(metrics)
                self._history_injection_metrics.update({key.replace("history/", "history/state_"): value for key, value in metrics.items()})
            state_emb = add_residual_fp32(state_emb, state_residual)
''')
base=replace_once(base,'        action_time_dim = action_time_emb.shape[1]\n', '''        if action_residual is not None:
            from History.metrics import add_residual_fp32, residual_metrics
            if action_residual.shape != (bsize, action_time_emb.shape[-1]):
                raise ValueError("Shared action history must have shape [batch, width]")
            expanded = action_residual[:, None].expand_as(action_time_emb)
            if self.training:
                active = None if history_active is None else history_active[:, None].expand(bsize, action_time_emb.shape[1]).flatten()
                metrics = residual_metrics(expanded.flatten(0, 1), action_time_emb.flatten(0, 1), active)
                self._history_injection_metrics.update({key.replace("history/", "history/action_"): value for key, value in metrics.items()})
            action_time_emb = add_residual_fp32(action_time_emb, expanded)
        action_time_dim = action_time_emb.shape[1]
''')
v2=files['modeling_lingbot_vla_v2.py']
v2=replace_once(v2,'        future_video_current_patch=None,\n    ) -> Tensor:', '        future_video_current_patch=None,\n        state_residual=None,\n        action_residual=None,\n        history_active=None,\n        probe_action_only=False,\n    ) -> Tensor:')
v2=replace_once(v2,'            state, x_t, time\n','            state, x_t, time, state_residual=state_residual, action_residual=action_residual, history_active=history_active\n')
v2=replace_once(v2,'        image_grid_thw=None,\n    ) -> Tensor:\n        """Do a full', '        image_grid_thw=None,\n        state_residual=None,\n        action_residual=None,\n    ) -> Tensor:\n        """Do a full')
v2=replace_once(v2,'                prefix_position_ids=prefix_position_ids,\n            )\n\n            x_t', '                prefix_position_ids=prefix_position_ids,\n                state_residual=state_residual,\n                action_residual=action_residual,\n            )\n\n            x_t')
v2=replace_once(v2,'        prefix_position_ids=None,\n    ):\n        """Predict velocity', '        prefix_position_ids=None,\n        state_residual=None,\n        action_residual=None,\n    ):\n        """Predict velocity')
v2=replace_once(v2,'            timestep,\n        )\n\n        suffix_len', '            timestep,\n            state_residual=state_residual,\n            action_residual=action_residual,\n        )\n\n        suffix_len')
v2=replace_once(v2,'        future_video_current_patch=None,\n        **kwargs','        future_video_current_patch=None,\n        state_residual=None,\n        action_residual=None,\n        history_active=None,\n        probe_action_only=False,\n        **kwargs')
v2=replace_once(v2,'            future_video_current_patch=future_video_current_patch,\n        )\n\n        if joint_mask', '            future_video_current_patch=future_video_current_patch,\n            state_residual=state_residual,\n            action_residual=action_residual,\n            history_active=history_active,\n            probe_action_only=probe_action_only,\n        )\n\n        if joint_mask')
v2=replace_once(v2,'        align_metrics = {}\n        if self.config.align_params != {}:',
    '        align_metrics = {}\n        if self.config.align_params != {} and not probe_action_only:')
# Report denominator within the wrapped model, where FSDP state-proj weights exist.
v2=replace_once(v2,'        if align_metrics:\n            moe_metrics.update(align_metrics)', '''        moe_metrics.update(getattr(self, "_history_injection_metrics", {}))
        if align_metrics:
            moe_metrics.update(align_metrics)''')
with (ROOT/'History/integration.patch').open('w') as out:
    for name,after in [('modeling_lingbot_vla.py',base),('modeling_lingbot_vla_v2.py',v2)]:
        out.writelines('\n' if line==' \n' else line for line in difflib.unified_diff(files[name].splitlines(True),after.splitlines(True),fromfile='a/'+prefix+name,tofile='b/'+prefix+name))
