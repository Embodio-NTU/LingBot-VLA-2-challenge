"""Attach immutable same-frame memory sidecars after original image processing."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset


class HistoryDataset(Dataset):
    def __init__(self, original, sidecars):
        self.original=original;self.sidecars=Path(sidecars) if sidecars else None;self.tables=[];self.contexts=[]
        if self.sidecars is None:return
        stats=json.loads((self.sidecars/'normalization.json').read_text())
        self.kind=stats['kind']
        for taskpath,ds in zip(original.repo_ids,original._datasets):
            task=Path(taskpath).name
            x=np.load(self.sidecars/f'{task}.npy',mmap_mode='r');v=np.load(self.sidecars/f'{task}.valid.npy',mmap_mode='r')
            if len(x)!=len(ds) or len(v)!=len(ds):raise ValueError(f'History/sample length mismatch {task}')
            if x.shape[1:]!=(11,14 if self.kind=='target_v2' else 12) or v.shape[1:] not in ((),(10,)):
                raise ValueError(f'History/mask dimensions mismatch {task}')
            self.tables.append((x,v))
            if self.kind=='target_v2':
                dense=np.load(self.sidecars/f'{task}.dense.npy',mmap_mode='r')
                steps=np.load(self.sidecars/f'{task}.step.npy',mmap_mode='r')
                from .perturbations import DENSE_LENGTH
                if dense.shape!=(len(ds),DENSE_LENGTH,14) or steps.shape!=(len(ds),):
                    raise ValueError('Invalid dense history sidecar shape')
                grippers=np.load(self.sidecars/f'{task}.grippers.npy',mmap_mode='r')
                episodes=np.load(self.sidecars/f'{task}.episode.npy',mmap_mode='r')
                global_features=np.load(self.sidecars/f'{task}.global.npy',mmap_mode='r')
                if grippers.shape!=(50,stats['max_prefix_length'],2) or episodes.shape!=(len(ds),) or global_features.shape!=(len(ds),4):
                    raise ValueError('Invalid complete gripper history sidecars')
                self.contexts.append((dense,steps,grippers,episodes,global_features))
    def __len__(self):return len(self.original)

    def augmentation_set_epoch(self, epoch):
        return self.original.augmentation_set_epoch(epoch)

    def configure_augmentation_clock(self, seed):
        return self.original.configure_augmentation_clock(seed)

    def __getitem__(self,index):
        # Never let upstream retry a different frame while keeping this history.
        item=self.original.getdata(index)
        if self.sidecars is None:return item
        if not isinstance(item,dict):raise TypeError('Expected original VLA dict')
        ds=int(np.searchsorted(self.original.dataset_start_index,index,side='right')-1)
        local=index-self.original.dataset_start_index[ds];x,v=self.tables[ds]
        item['history_raw']=torch.from_numpy(np.array(x[local],copy=True))
        item['history_valid']=torch.as_tensor(np.array(v[local],copy=True),dtype=torch.bool)
        if self.kind=='target_v2':
            dense,steps,grippers,episodes,global_features=self.contexts[ds]
            item['history_dense']=torch.from_numpy(np.array(dense[local],copy=True))
            item['history_step']=torch.tensor(int(steps[local]),dtype=torch.long)
            prefix=np.array(grippers[int(episodes[local])],copy=True)
            prefix[int(steps[local])+1:]=0
            item['history_gripper_sequence']=torch.from_numpy(prefix)
            item['history_gripper_global']=torch.from_numpy(np.array(global_features[local],copy=True))
        return item
