import ast,unittest
from pathlib import Path
import numpy as np
s=Path(__file__).with_name('run_robotwin_c2r.py').read_text()
f=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef) and x.name=='gt_depth_m')
ns={'np':np};exec(compile(ast.Module(body=[f],type_ignores=[]),'<actual gt conversion>','exec'),ns)
class TestGTDepth(unittest.TestCase):
 def setUp(self):
  self.names=('head_camera','left_camera','right_camera')
  self.views={n:{'depth':np.full((240,320),v,dtype=np.float64)} for n,v in zip(self.names,[500,1000,1500])}
 def test_units_and_camera_order(self):
  x=ns['gt_depth_m'](self.views,self.names)
  np.testing.assert_array_equal(x[:,0,0],[.5,1.,1.5]);self.assertEqual(x.dtype,np.float32)
 def test_background_zero_preserved(self):
  self.views[self.names[0]]['depth'][0,0]=0
  self.assertEqual(ns['gt_depth_m'](self.views,self.names)[0,0,0],0)
 def test_invalid_inputs_rejected(self):
  for value in [np.nan,np.inf,-1]:
   self.views[self.names[0]]['depth'][0,0]=value
   with self.assertRaises(ValueError):ns['gt_depth_m'](self.views,self.names)
 def test_missing_view_rejected(self):
  del self.views[self.names[2]]
  with self.assertRaises(KeyError):ns['gt_depth_m'](self.views,self.names)
if __name__=='__main__':unittest.main()
