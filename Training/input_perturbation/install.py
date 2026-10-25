"""Install into a fresh source copy; the official source stays untouched."""
from pathlib import Path
import shutil


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'Unexpected integration source: {path}: {old[:80]}')
    path.write_text(text.replace(old, new))


def install(source):
    source = Path(source)
    target = source / 'lingbotvla/models/vla/lingbot_vla'
    if (target / 'input_perturbation.py').exists():
        raise ValueError('Input perturbation integration requires a fresh source copy')
    here = Path(__file__).parent
    shutil.copy2(here / 'module.py', target / 'input_perturbation.py')
    shutil.copy2(here / 'config.py', target / 'input_perturbation_config.py')
    shutil.copy2(here / 'checkpoint.py', source / 'lingbotvla/checkpoint/input_perturbation.py')
    replace_once(target / 'configuration_lingbot_vla.py',
                 '        self.architectures = ["LingbotVlaPolicy"]',
                 '        self.input_perturbation = kwargs.pop("input_perturbation", {}) or {}\n'
                 '        self.architectures = ["LingbotVlaPolicy"]')
    model = target / 'modeling_lingbot_vla_v2.py'
    history = 'probe_action_only=False' in model.read_text()
    history_arguments = ('        state_residual=None,\n        action_residual=None,\n'
                         '        history_active=None,\n        probe_action_only=False,\n') if history else ''
    paired_arguments = '        paired_state_noise=None,\n        paired_state_drop=None,\n' if history else ''
    replace_once(model,
                 '        image_grid_thw=None,\n    ):\n        if image_grid_thw is None:',
                 '        image_grid_thw=None,\n        input_perturbation_gates=None,\n    ):\n        if image_grid_thw is None:')
    replace_once(model,
                 '        future_video_current_patch=None,\n' + history_arguments + '    ) -> Tensor:',
                 '        future_video_current_patch=None,\n' + history_arguments + paired_arguments +
                 '        input_perturbation_gates=None,\n    ) -> Tensor:')
    replace_once(model,
                 '        future_video_current_patch=None,\n' + history_arguments + '        **kwargs',
                 '        future_video_current_patch=None,\n' + history_arguments + paired_arguments +
                 '        input_perturbation_gates=None,\n        **kwargs')
    history_forward = ('            state_residual=state_residual,\n            action_residual=action_residual,\n'
                       '            history_active=history_active,\n            probe_action_only=probe_action_only,\n') if history else ''
    paired_forward = ('            paired_state_noise=paired_state_noise,\n'
                      '            paired_state_drop=paired_state_drop,\n') if history else ''
    replace_once(model,
                 '            future_video_current_patch=future_video_current_patch,\n' + history_forward + '        )',
                 '            future_video_current_patch=future_video_current_patch,\n' + history_forward + paired_forward +
                 '            input_perturbation_gates=input_perturbation_gates,\n        )')
    replace_once(model,
                 '            image_grid_thw=image_grid_thw,\n        )\n        time_embs, suffix_embs',
                 '            image_grid_thw=image_grid_thw,\n'
                 '            input_perturbation_gates=input_perturbation_gates,\n        )\n        time_embs, suffix_embs')
    replace_once(model, 'class FlowMatchingV2(FlowMatchingV1):',
                 'from .input_perturbation import InputPerturbation\n\n\nclass FlowMatchingV2(FlowMatchingV1):')
    replace_once(model,
                 '        self.state_proj = nn.Linear(self.config.max_state_dim, self.config.proj_width)',
                 '        vision_config = self.qwenvl_with_expert.qwenvl.config\n'
                 '        self.input_perturbation = InputPerturbation(\n'
                 '            getattr(config, "input_perturbation", {}), config.max_state_dim,\n'
                 '            vision_config.text_config.hidden_size,\n'
                 '            len(vision_config.vision_config.deepstack_visual_indexes),\n'
                 '        )\n'
                 '        self.state_proj = nn.Linear(self.config.max_state_dim, self.config.proj_width)')
    replace_once(model,
                 '        cfg = self.qwenvl_with_expert.qwenvl.config\n        visual_token_id = cfg.image_token_id',
                 '        img_emb, deepstack_embs = self.input_perturbation.perturb_visual(\n'
                 '            img_emb, deepstack_embs, img_masks, input_perturbation_gates\n'
                 '        )\n'
                 '        cfg = self.qwenvl_with_expert.qwenvl.config\n        visual_token_id = cfg.image_token_id')
    suffix_arguments = ', state_residual=state_residual, action_residual=action_residual, history_active=history_active' if history else ''
    state_arguments = ', paired_state_noise, paired_state_drop' if history else ''
    replace_once(model,
                 '        time_embs, suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(\n'
                 '            state, x_t, time' + suffix_arguments + '\n        )',
                 '        state = self.input_perturbation.perturb_state(state, input_perturbation_gates' + state_arguments + ')\n'
                 '        time_embs, suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(\n'
                 '            state, x_t, time' + suffix_arguments + '\n        )')
    # The vendor post_training loader rejects missing keys, including newly added
    # parameters. Initialize ONLY the entire new module when loading the old base.
    replace_once(source / 'lingbotvla/models/module_utils.py',
                 '    if post_training:\n        assert len(parameter_names) == 0,',
                 '    from .vla.lingbot_vla.input_perturbation import parameter_names as input_parameter_names\n'
                 '    new_names = input_parameter_names(model)\n'
                 '    missing_new = parameter_names & new_names\n'
                 '    if missing_new and missing_new != new_names:\n'
                 '        raise ValueError("Incomplete input perturbation weights in model checkpoint")\n'
                 '    for name in sorted(missing_new):\n'
                 '        param = model.get_parameter(name)\n'
                 '        value = torch.zeros(param.shape, dtype=param.dtype, device=init_device)\n'
                 '        _dispatch_parameter(model, name, value, dtensor_factory)\n'
                 '        parameter_names.remove(name)\n'
                 '    if post_training:\n        assert len(parameter_names) == 0,')


def install_dataset_gates(source):
    """Install after the augmentation patch, before any hard-task integration."""
    target = Path(source) / 'lingbotvla/data/vla_data'
    shutil.copy2(Path(__file__).parent / 'gating.py', target / 'input_gates.py')
    dataset = target / 'base_dataset.py'
    replace_once(dataset,
                 '        if self.aug_index is not None and sample_enabled(self.aug_config, int(self.aug_clock[0]), int(self.aug_clock[1]), self.aug_offset + idx):',
                 '        gates = None\n'
                 '        if self.aug_config.get("mixture") is not None:\n'
                 '            from .input_gates import sample_gates\n'
                 '            gates = sample_gates(self.aug_config["mixture"], int(self.aug_clock[0]), int(self.aug_clock[1]), self.aug_offset + idx)\n'
                 '        use_v6 = gates[1] if gates is not None else sample_enabled(self.aug_config, int(self.aug_clock[0]), int(self.aug_clock[1]), self.aug_offset + idx)\n'
                 '        global_clean = None\n'
                 '        if self.aug_config.get("paired10500"):\n'
                 '            from .input_gates import sample_global_clean\n'
                 '            global_clean = sample_global_clean(self.aug_config["mixture"], int(self.aug_clock[0]), int(self.aug_clock[1]), self.aug_offset + idx)\n'
                 '            if self.aug_config.get("strong_visual"):\n'
                 '                use_v6 = not global_clean\n'
                 '        if self.aug_index is not None and use_v6:')
    replace_once(dataset,
                 '            context.seen = seen\n',
                 '            context.seen = seen\n'
                 '            if self.aug_config.get("strong_visual") and gates is not None and not gates[1]:\n'
                 '                context.config = dict(context.config, instruction_swap={"enabled": False})\n')
    replace_once(dataset,
                 '            item = self.transform(item, raw_item, self.feature_transform.feature_config.images, self.feature_transform.key_mapping)\n        return item',
                 '            item = self.transform(item, raw_item, self.feature_transform.feature_config.images, self.feature_transform.key_mapping)\n'
                 '        if gates is not None:\n'
                 '            item["input_perturbation_gates"] = torch.tensor(gates, dtype=torch.bool)\n'
                 '        if global_clean is not None:\n'
                 '            item["paired_global_clean"] = torch.tensor(global_clean, dtype=torch.bool)\n'
                 '            metrics = getattr(context, "strong_metrics", {}) if context is not None else {}\n'
                 '            item["paired_visual_metrics"] = torch.tensor([float(use_v6), sum(value["requested"] for value in metrics.values()), sum(value["applied"] for value in metrics.values()), sum(value["protected_fraction"] for value in metrics.values()), len(metrics)], dtype=torch.float32)\n'
                 '        return item')
