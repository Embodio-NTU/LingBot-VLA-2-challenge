import unittest
from dataclasses import replace
import torch
from s1_logic import S1Config, SampleStream
from s1_microbatch import load_microbatch,iter_microbatches


class Dataset:
    def get(self, index, gen, photo, style):
        return dict(index=index, augmentation=torch.rand(3, generator=gen), photo=photo, style=style)


class MicrobatchTests(unittest.TestCase):
    def collect(self, batch, stream, count):
        config=replace(S1Config(), microbatch=batch, accumulation=16//batch)
        result=[]
        for _ in range(count//batch):
            samples, gens, decisions, positions=load_microbatch(Dataset(),stream,config,300)
            for sample,gen,decision,position in zip(samples,gens,decisions,positions):
                result.append((sample['index'],position,sample['augmentation'].tolist(),
                    {k:v.tolist() for k,v in decision.items()},torch.rand(5,generator=gen).tolist()))
        return result

    def test_grouping_preserves_ordinal_rng_and_epoch_crossing(self):
        for rank in range(4):
            expected=self.collect(1,SampleStream(37,42,rank,4),32)
            for batch in (4,8,16):
                self.assertEqual(expected,self.collect(batch,SampleStream(37,42,rank,4),32))

    def test_batch_boundary_resume_matches_uninterrupted(self):
        stream=SampleStream(37,42,2,4)
        self.collect(8,stream,16)
        state=stream.state_dict()
        expected=self.collect(8,stream,16)
        resumed=SampleStream(37,42,2,4);resumed.load_state_dict(state)
        self.assertEqual(expected,self.collect(8,resumed,16))

    def test_prefetch_matches_serial_and_drains_at_update_boundary(self):
        def collect(prefetch):
            config=replace(S1Config(),microbatch=8,accumulation=2,cpu_prefetch=prefetch)
            stream=SampleStream(37,42,1,4);result=[]
            for samples,gens,decisions,positions in iter_microbatches(Dataset(),stream,config,300,2):
                for s,g,d,p in zip(samples,gens,decisions,positions):
                    result.append((p,s['augmentation'].tolist(),{k:v.tolist() for k,v in d.items()},torch.rand(5,generator=g).tolist()))
            self.assertEqual(stream.cursor,16)
            return result,stream.state_dict()
        self.assertEqual(collect(False),collect(True))


if __name__=='__main__':unittest.main()
