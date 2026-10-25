import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import torch
from .sampler import HardTaskSampler, frame_weights
from .build import semantics, workbook_rows

ROOT=Path(__file__).resolve().parents[2]


def fixture(path):
    # Equal task probabilities must not become frame-length-weighted.
    tasks=[]
    for name,p,lengths in [('p1',.8,[2,8]),('p2',.2,[3,7])]:
        cursor=0;eps=[]
        for i,n in enumerate(lengths):
            eps.append(dict(episode=i,**{'from':cursor,'to':cursor+n},length=n,conditional_probability=.5));cursor+=n
        tasks.append(dict(task=name,probability=p,frames=10,episodes=eps))
    obj={'tasks':tasks};path.write_text(json.dumps(obj))
    dataset=SimpleNamespace(repo_ids=['/data/p1','/data/p2'],_datasets=[SimpleNamespace(dataset=SimpleNamespace(num_frames=10,num_episodes=50)) for _ in range(2)],dataset_start_index=[0,10],hard_sampling_manifest=str(path))
    class Dataset(torch.utils.data.Dataset):
        def __init__(self):self.__dict__.update(dataset.__dict__)
        def __len__(self):return 20
        def __getitem__(self,i):return i
    return Dataset(),obj


class SamplingTests(unittest.TestCase):
    def test_distribution_and_length_correction(self):
        with TemporaryDirectory() as d:
            ds,m=fixture(Path(d)/'manifest.json');w=frame_weights(ds,m)
            self.assertAlmostEqual(float(w[:10].sum()),.8)
            self.assertAlmostEqual(float(w[:2].sum()),.4)
            self.assertAlmostEqual(float(w[2:10].sum()),.4)
            draws=torch.multinomial(w,100000,True,generator=torch.Generator().manual_seed(42))
            self.assertLess(abs(float((draws<10).float().mean())-.8),.01)

    def test_distributed_stream_and_resume(self):
        with TemporaryDirectory() as d:
            ds,_=fixture(Path(d)/'manifest.json')
            ranks=[]
            for rank in range(4):
                s=HardTaskSampler(ds,4,rank,seed=42);s.set_epoch(3)
                it=iter(s);prefix=[next(it),next(it)];state=copy.deepcopy(s.state_dict());tail=list(it)
                resumed=HardTaskSampler(ds,4,rank,seed=42);resumed.load_state_dict(state)
                self.assertEqual(tail,list(resumed));ranks.append(prefix+tail)
                bad=HardTaskSampler(ds,4,rank,seed=43)
                with self.assertRaises(ValueError):bad.load_state_dict(state)
            stream=[ranks[r][i] for i in range(5) for r in range(4)]
            single=HardTaskSampler(ds,1,0,seed=42);single.set_epoch(3)
            self.assertEqual(stream,list(single))

    def test_stateful_loader_prefetch_resume(self):
        from torchdata.stateful_dataloader import StatefulDataLoader
        with TemporaryDirectory() as d:
            ds,_=fixture(Path(d)/'manifest.json')
            loader=StatefulDataLoader(ds,batch_size=2,sampler=HardTaskSampler(ds,1,0,seed=42),num_workers=2)
            it=iter(loader);next(it);next(it);state=copy.deepcopy(loader.state_dict());tail=[b.tolist() for b in it]
            clone=StatefulDataLoader(ds,batch_size=2,sampler=HardTaskSampler(ds,1,0,seed=42),num_workers=2)
            clone.load_state_dict(state);self.assertEqual(tail,[b.tolist() for b in clone])

    def test_real_manifest_contract(self):
        m=json.loads((ROOT/'Training/data/hard_p1p2_v6/manifest.json').read_text());ts=m['tasks']
        self.assertEqual(len(ts),48);self.assertEqual(sum(t['tier']=='P1' for t in ts),35)
        self.assertEqual(sum(len(t['episodes']) for t in ts),2400)
        self.assertEqual(sum(t['frames'] for t in ts),523440)
        self.assertAlmostEqual(sum(t['probability'] for t in ts if t['tier']=='P1'),140/153)
        self.assertGreater(min(t['weight'] for t in ts if t['tier']=='P1'),max(t['weight'] for t in ts if t['tier']=='P2'))
        for t in ts:
            self.assertAlmostEqual(sum(e['conditional_probability'] for e in t['episodes']),1)
            self.assertTrue(all(.8<=e['semantic_factor']<=1.25 for e in t['episodes']))

    def test_target_destination_separation(self):
        def labels(task,text):return semantics(task,[text]*10)[:2]
        self.assertEqual(labels('place_a2b_left','Move the red toycar to the blue phone.'),('toycar','red'))
        self.assertEqual(labels('place_dual_shoes','Put the white shoe into the orange shoe-box.'),('shoe','white'))
        self.assertEqual(labels('stamp_seal','Grab the red seal and stamp Beige.'),('seal','red'))
        self.assertEqual(labels('blocks_ranking_size','Arrange the large block and small block.'),('block','unspecified'))

if __name__=='__main__':unittest.main()
