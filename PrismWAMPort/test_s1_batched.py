import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from s1_batched import cat_prefix_inputs,flow_per_example
from s1_logic import sample_flow,generator


class BatchedTests(unittest.TestCase):
    def test_prefix_language_padding_is_masked(self):
        a=dict(images=torch.ones(1,3,2,2),lang_tokens=torch.tensor([[2,3]]),lang_masks=torch.tensor([[True,True]]))
        b=dict(images=torch.zeros(1,3,2,2),lang_tokens=torch.tensor([[9]]),lang_masks=torch.tensor([[True]]))
        result=cat_prefix_inputs([a,b])
        self.assertEqual(result['lang_tokens'].tolist(),[[2,3],[9,0]])
        self.assertEqual(result['lang_masks'].tolist(),[[True,True],[True,False]])
        self.assertTrue(torch.equal(result['images'][1],b['images'][0]))

    def test_trainable_prefix_graph_and_validation_no_grad(self):
        from s1_batched import encode_batch
        layer = torch.nn.Linear(3, 2)
        def prefix(**inputs):
            return layer(inputs['images']), inputs['lang_masks'], None
        runtime = SimpleNamespace(model=SimpleNamespace(device='cpu',torch_dtype=torch.float32),
            prefix=prefix, prefix_inputs=lambda sample: sample)
        samples=[dict(images=torch.ones(1,3)*i,lang_masks=torch.ones(1,1,dtype=torch.bool)) for i in (1,2)]
        with patch('s1_batched._encode_star_batch',return_value=('frozen',)):
            hidden,mask,*star=encode_batch(runtime,samples,[None]*2,[None]*2,None)
            hidden.sum().backward()
            self.assertIsNotNone(layer.weight.grad)
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertEqual(star,['frozen'])
            with torch.no_grad():
                hidden,_,_=encode_batch(runtime,samples,[None]*2,[None]*2,None)
            self.assertFalse(hidden.requires_grad)

    def test_flow_randomness_independent_of_batch_grouping(self):
        class Scheduler:
            shift=5;num_train_timesteps=1000
            def _phi(self,x,shift):return shift*x/(1+(shift-1)*x)
            def add_noise(self,x,n,t):return x+n*t.reshape(-1,1)/1000
            def training_target(self,x,n,t):return n-x
        schedulers=(Scheduler(),Scheduler())
        clean=(torch.arange(12).float().reshape(4,3),torch.ones(4,2))
        for coupling in ('shared','independent'):
            batch=flow_per_example(schedulers,clean,[generator(3,i) for i in range(4)],coupling)
            singles=[sample_flow(schedulers,tuple(x[i:i+1] for x in clean),generator(3,i),coupling) for i in range(4)]
            for section in range(3):
                for branch in range(2):
                    self.assertTrue(torch.equal(batch[section][branch],torch.cat([r[section][branch] for r in singles])))


if __name__=='__main__':unittest.main()
