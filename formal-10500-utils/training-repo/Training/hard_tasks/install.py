"""Install weighted sampling into a fresh, already augmentation-patched source."""
from pathlib import Path
import shutil


def replace_once(path, old, new):
    text=path.read_text()
    if text.count(old)!=1: raise ValueError(f'Unexpected integration source: {path}')
    path.write_text(text.replace(old,new))


def install(source):
    source=Path(source)
    shutil.copy2(Path(__file__).with_name('sampler.py'),source/'lingbotvla/data/hard_sampler.py')
    replace_once(source/'lingbotvla/utils/arguments.py',
        '    image_augment: bool = field(',
        '    hard_sampling_manifest: str = field(default="", metadata={"help": "Clean hard-task sampling manifest"})\n    image_augment: bool = field(')
    replace_once(source/'lingbotvla/data/vla_data/multi_vla_dataset.py',
        '        self.config = config',
        '        self.hard_sampling_manifest = getattr(dataset_config, "hard_sampling_manifest", "")\n        self.config = config')
    replace_once(source/'lingbotvla/data/data_loader.py',
        '        sampler = StatefulDistributedSampler(',
        '        from .hard_sampler import HardTaskSampler\n        sampler_class = HardTaskSampler if getattr(dataset, "hard_sampling_manifest", "") else StatefulDistributedSampler\n        sampler = sampler_class(')
