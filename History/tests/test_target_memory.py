import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from History.target_memory import target_features,TargetEpisodeHistory,validate_target_request
from History.dataset import HistoryDataset


class TargetTests(unittest.TestCase):
    def test_indices_reference_and_age(self):
        b=TargetEpisodeHistory();b.reset(np.zeros(14))
        for t in range(1,36):b.append(t,np.full(14,t))
        raw=validate_target_request(b.request(),35)
        f=target_features(raw[None])
        torch.testing.assert_close(f[0,:,0],-torch.arange(3,31,3).float())
        self.assertTrue(torch.equal(f[...,-1],-torch.arange(3,31,3)[None]/30))
        self.assertEqual(f[...,12:18].count_nonzero(),0)
        with self.assertRaises(ValueError):validate_target_request(dict(history_kind='target',history_step=35),35)
        b.reset(np.zeros(14));self.assertIsNone(validate_target_request(b.request(),0))
    def test_noise_independence_and_bound(self):
        raw=torch.zeros(100,11,12);before=torch.get_rng_state()
        f=target_features(raw,generator=torch.Generator().manual_seed(6),noise_std=.002)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertLessEqual(f[...,:12].abs().max(),.006)
        self.assertGreater(f[...,:12].std(),.0018)
    def test_dataset_cannot_silently_switch_frames(self):
        class Original:
            repo_ids=[];_datasets=[]
            def __len__(self):return 1
            def __getitem__(self,i):return {'silently_retried':True}
            def getdata(self,i):raise RuntimeError('Broken requested image')
        ds=HistoryDataset(Original(),None)
        with self.assertRaisesRegex(RuntimeError,'Broken requested image'):ds[0]


if __name__=='__main__':unittest.main()
