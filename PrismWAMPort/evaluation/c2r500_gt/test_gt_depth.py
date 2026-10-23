import ast,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

def extract(path,name,namespace):
 tree=ast.parse(Path(path).read_text());node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace);return namespace[name]
base=Path(__file__).resolve().parent
convert=extract(base/'run_robotwin_c2r.py','gt_depth_m',{'np':np})
class FakeTensor:
 def __init__(self,x):self.x=x
 def unsqueeze(self,axis):self.x=np.expand_dims(self.x,axis);return self
 def contiguous(self):return self
upstream=base.parent/'colab_stage/PrismWAM/src/prismwam/datasets/robotwin_depth_dataset.py'
normalize=extract(upstream,'_normalize_depth',{'np':np,'torch':SimpleNamespace(Tensor=FakeTensor,from_numpy=FakeTensor)}) if upstream.exists() else None
class TestGTDepth(unittest.TestCase):
 def setUp(self):
  self.names=('head_camera','left_camera','right_camera');self.views={n:{'depth':np.full((240,320),v,dtype=np.float64)} for n,v in zip(self.names,[500,1000,1500])}
 def test_units_camera_order(self):np.testing.assert_array_equal(convert(self.views,self.names)[:,0,0],[.5,1,1.5])
 def test_zero_preserved(self):
  self.views[self.names[0]]['depth'][0,0]=0;self.assertEqual(convert(self.views,self.names)[0,0,0],0)
 def test_native_edge_semantics_and_receipt(self):
  self.views[self.names[0]]['depth'][0,:6]=[np.nan,np.inf,-np.inf,-10,2000,500];audit={};x=convert(self.views,self.names,audit)
  np.testing.assert_array_equal(x[0,0,:6],[1.5,1.5,0,0,1.5,.5]);self.assertEqual(audit['nan'],1);self.assertEqual(audit['first_sanitized_frame']['observation_index'],0)
  if normalize:
   raw=self.views[self.names[0]]['depth'].astype(np.float32)[None]/1000
   ref=normalize(SimpleNamespace(depth_min=0.,depth_max=1.5),raw).x
   np.testing.assert_array_equal(x[0][None,None]/1.5*2-1,ref)
 def test_shape_rejected(self):
  for n in self.names:self.views[n]['depth']=np.ones((10,20))
  with self.assertRaisesRegex(ValueError,'shape'):convert(self.views,self.names)
 def test_missing_view_rejected(self):
  del self.views[self.names[2]]
  with self.assertRaises(KeyError):convert(self.views,self.names)
if __name__=='__main__':unittest.main()
