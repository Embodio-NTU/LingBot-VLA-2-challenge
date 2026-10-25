"""Install the action-side RGB cut into a fresh paired10500 source copy.

Run after the History patch and the input perturbation installer; the anchors
below exist only in that combined source.
"""
from pathlib import Path
import shutil

from input_perturbation.install import replace_once


def install(source):
    target = Path(source) / 'lingbotvla/models/vla/lingbot_vla'
    if (target / 'depth_priority.py').exists():
        raise ValueError('Depth priority integration requires a fresh source copy')
    if not (target / 'input_perturbation.py').exists():
        raise ValueError('Depth priority integration requires the input perturbation integration first')
    shutil.copy2(Path(__file__).parent / 'attention.py', target / 'depth_priority.py')
    replace_once(target / 'configuration_lingbot_vla.py',
                 '        self.input_perturbation = kwargs.pop("input_perturbation", {}) or {}\n',
                 '        self.input_perturbation = kwargs.pop("input_perturbation", {}) or {}\n'
                 '        self.depth_priority = kwargs.pop("depth_priority", {}) or {}\n')
    model = target / 'modeling_lingbot_vla_v2.py'
    replace_once(model, 'from .input_perturbation import InputPerturbation\n',
                 'from .input_perturbation import InputPerturbation\n'
                 'from .depth_priority import cut_action_to_rgb_\n')
    replace_once(model,
                 '        paired_state_drop=None,\n        input_perturbation_gates=None,\n    ) -> Tensor:',
                 '        paired_state_drop=None,\n        input_perturbation_gates=None,\n'
                 '        action_rgb_cut_ratio=None,\n    ) -> Tensor:')
    replace_once(model,
                 '        input_perturbation_gates=None,\n        **kwargs',
                 '        input_perturbation_gates=None,\n        action_rgb_cut_ratio=None,\n        **kwargs')
    replace_once(model,
                 '            input_perturbation_gates=input_perturbation_gates,\n        )\n\n        if joint_mask is not None:',
                 '            input_perturbation_gates=input_perturbation_gates,\n'
                 '            action_rgb_cut_ratio=action_rgb_cut_ratio,\n        )\n\n        if joint_mask is not None:')
    # Training forward only: predict_velocity (inference) keeps full RGB access.
    replace_once(model,
                 '            suffix_row_start=prefix_len,\n            prefix_len=prefix_len,\n        )\n'
                 '        position_ids = self._build_full_position_ids(prefix_position_ids, prefix_pad_masks, suffix_pad_masks)',
                 '            suffix_row_start=prefix_len,\n            prefix_len=prefix_len,\n        )\n'
                 '        action_rgb_cut_fraction = None\n'
                 '        if action_rgb_cut_ratio is not None and self.training:\n'
                 '            att_2d_masks, action_rgb_cut_fraction = cut_action_to_rgb_(\n'
                 '                att_2d_masks, prefix_len, visual_pos_masks, action_rgb_cut_ratio,\n'
                 '                (getattr(self.config, "depth_priority", {}).get("action_rgb_cut") or {}).get("granularity", "view"),\n'
                 '            )\n'
                 '        position_ids = self._build_full_position_ids(prefix_position_ids, prefix_pad_masks, suffix_pad_masks)')
    replace_once(model,
                 '        align_metrics = {}\n        if self.config.align_params != {} and not probe_action_only:',
                 '        align_metrics = {}\n'
                 '        if action_rgb_cut_fraction is not None:\n'
                 '            align_metrics["align/action_rgb_cut_fraction"] = action_rgb_cut_fraction\n'
                 '        if self.config.align_params != {} and not probe_action_only:')
