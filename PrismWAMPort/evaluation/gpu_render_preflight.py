"""Fast GPU/renderer acceptance gate, before allocating policy weights."""
import argparse,json,subprocess,time
from pathlib import Path
import numpy as np,torch,sapien
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
report={'status':'RUNNING','torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'compute_capability':list(torch.cuda.get_device_capability()),'host_meminfo':Path('/proc/meminfo').read_text().splitlines()[:3]}
try:
 assert 'RTX PRO 6000' in report['gpu'], 'Verify unexpected G4 hardware before proceeding'
 free,total=torch.cuda.mem_get_info();report.update(free_bytes=free,total_bytes=total)
 assert free>=72*1024**3,'Insufficient free VRAM'
 import curobo
 from curobo.wrap.reacher.motion_gen import MotionGen,MotionGenConfig
 report['curobo_motion_gen_import']=True
 engine=sapien.Engine();renderer=sapien.SapienRenderer(offscreen_only=True);engine.set_renderer(renderer)
 scene=engine.create_scene();scene.set_ambient_light([.5,.5,.5]);camera=scene.add_camera('probe',64,64,1.,.1,10)
 scene.update_render();camera.take_picture();pixels=camera.get_picture('Color')
 assert pixels.shape==(64,64,4) and np.isfinite(pixels).all()
 report.update(status='GPU_RENDER_PREFLIGHT_PASS',render_shape=list(pixels.shape))
except BaseException as error:
 report.update(status='GPU_RENDER_PREFLIGHT_FAILED',error=repr(error));raise
finally:a.out.write_text(json.dumps(report,indent=2))
