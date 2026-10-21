"""Attach immutable same-frame memory sidecars after original image processing."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class HistoryDataset(Dataset):
    def __init__(self, original, sidecars):
        self.original=original;self.sidecars=Path(sidecars) if sidecars else None;self.tables=[]
        if self.sidecars is None:return
        for taskpath,ds in zip(original.repo_ids,original._datasets):
            task=Path(taskpath).name
            x=np.load(self.sidecars/f'{task}.npy',mmap_mode='r');v=np.load(self.sidecars/f'{task}.valid.npy',mmap_mode='r')
            if len(x)!=len(ds) or len(v)!=len(ds):raise ValueError(f'History/sample length mismatch {task}')
            if x.shape[1:]!=(11,12) or v.shape[1:] not in ((),(10,)):
                raise ValueError(f'History/mask dimensions mismatch {task}')
            self.tables.append((x,v))
    def __len__(self):return len(self.original)
    def __getitem__(self,index):
        # Never let upstream retry a different frame while keeping this history.
        item=self.original.getdata(index)
        if self.sidecars is None:return item
        if not isinstance(item,dict):raise TypeError('Expected original VLA dict')
        ds=int(np.searchsorted(self.original.dataset_start_index,index,side='right')-1)
        local=index-self.original.dataset_start_index[ds];x,v=self.tables[ds]
        item['history_raw']=torch.from_numpy(np.array(x[local],copy=True))
        item['history_valid']=torch.as_tensor(np.array(v[local],copy=True),dtype=torch.bool)
        return item
