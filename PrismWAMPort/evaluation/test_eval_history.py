import numpy as np
from s1_eval_policy import ObservationHistory,mosaic
h=ObservationHistory(); k=np.tile(np.eye(3,dtype=np.float32),(3,1,1));s=np.arange(14,dtype=np.float32)
for t in range(35):
 x=np.full((3,240,320,3),t,dtype=np.uint8)
 h.append(x,k,s,'test task',t);x[:]=255
 expected=[max(0,t+i) for i in (-16,-12,-8,-4,0)]
 assert h.indices()==expected
 assert h.tensor()[:, :, 0,0,0].tolist()==[expected]*3
assert mosaic([x.float()/127.5-1 for x in h.tensor()]).shape==(3,5,384,320)
try:h.append(np.zeros((3,240,320,3),np.uint8),k,s,'test task',36)
except ValueError:pass
else:raise AssertionError('skipped observation accepted')
h.reset();assert h.step==-1 and h.first is None and not h.frames
h.append(np.zeros((3,240,320,3),np.uint8),k,s,'next episode',0)
assert h.indices()==[0]*5
print('PASS causal native-action history, owned buffers, mosaic and episode reset')
