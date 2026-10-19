import unittest
import numpy as np
import torch
from PIL import Image
from History.memory import HistoryEncoder
from History.target_memory import TargetEpisodeHistory
from History.evaluation.runtime import SessionMemory
from History.state_audit import fingerprint, assert_same


class RuntimeTests(unittest.TestCase):
    def test_mature_missing_is_error_and_current_must_match(self):
        b = TargetEpisodeHistory();b.reset(np.zeros(14))
        memory = SessionMemory(HistoryEncoder(), 'normal', 35, 0)
        r = dict(b.request(), **{'observation.state': np.zeros(14), '_executed_step': 0, '_executed_since_last': 0})
        self.assertEqual(memory.prepare(r), (None, False));memory.acknowledge(False)
        for i in range(1,36): b.append(i,np.full(14,i/100))
        r = dict(b.request(), **{'observation.state': np.full(14,.35), '_executed_step':35,'_executed_since_last':35})
        residual, used = memory.prepare(r)
        self.assertTrue(used);self.assertEqual(residual.count_nonzero(),0)
        self.assertEqual(memory.acknowledge(True)['history_use_fraction'],.5)
        broken = SessionMemory(HistoryEncoder(), 'normal',35,0);broken.calls=1
        with self.assertRaisesRegex(ValueError,'Missing'):
            broken.prepare({k:v for k,v in r.items() if k!='history_raw'})
        stale = SessionMemory(HistoryEncoder(), 'normal',35,0);stale.calls=1
        r['observation.state']=np.zeros(14)
        with self.assertRaisesRegex(ValueError,'current t'):
            stale.prepare(r)

    def test_off_strict_bypass_and_control_needs_no_history(self):
        e=HistoryEncoder()
        e.forward=lambda *a: self.fail('Disabled branch must never execute')
        for encoder,mode in [(e,'off'),(None,'normal')]:
            m=SessionMemory(encoder,mode,35,0);m.calls=1
            r=dict(_executed_since_last=35,_executed_step=35,history_kind='target',history_step=35)
            self.assertEqual(m.prepare(r),(None,False))

    def test_content_audit_detects_tensor_or_rng_corruption(self):
        x={'tensor':torch.tensor([1.,2.],dtype=torch.bfloat16),'rng':torch.Generator().get_state()}
        self.assertEqual(assert_same(x,x,'same'),fingerprint(x))
        y=dict(x,tensor=x['tensor']+1)
        with self.assertRaisesRegex(ValueError,'MISMATCH'):assert_same(x,y,'corrupt')
        image=Image.fromarray(np.zeros((2,2,3),dtype=np.uint8))
        self.assertEqual(fingerprint(image),fingerprint(image.copy()))


if __name__=='__main__':unittest.main()
