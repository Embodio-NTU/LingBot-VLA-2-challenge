import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


parser=argparse.ArgumentParser()
parser.add_argument('--evidence',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--remote-output',required=True)
parser.add_argument('--host',default='B6')
parser.add_argument('--python',default='/media/home/chenyuhong/lingbot/envs/lingbotvla/bin/python')
args=parser.parse_args()
directory=Path(args.output)
directory.mkdir(parents=True,exist_ok=False)
evidence=json.loads(Path(args.evidence).read_text())
rows=evidence['rows']
selected=[]
for task in ['lift_pot','move_can_pot','click_bell']:
    candidates=[row for row in rows if row['phase']=='D' and row['task']==task and row['setting']=='randomized' and row['model'] in ['history10k','control10k']]
    seeds=sorted({row['seed'] for row in candidates})[:3]
    selected.extend(row for row in candidates if row['seed'] in seeds)
for row in selected:
    row['review_id']=hashlib.sha256(('history-task-sample-v1:'+row['job_dir']).encode()).hexdigest()[:12]
selected.sort(key=lambda row:row['review_id'])
remote_root=args.remote_output
script='selected='+repr(selected)+'\nroot='+repr(remote_root)+'\n'+r'''
from pathlib import Path
import hashlib,json,subprocess,textwrap
import numpy as np
from PIL import Image,ImageDraw
root=Path(root);root.mkdir(exist_ok=False)
records=[]
for row in selected:
 video=Path(row['job_dir'])/'rollout.mp4'
 meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','json',str(video)],text=True))['streams'][0]
 count=int(meta['nb_frames'])
 chosen=sorted(set(np.linspace(0,count-1,min(count,12),dtype=int).tolist()))
 selection='+'.join('eq(n\\,'+str(index)+')' for index in chosen)
 raw=subprocess.check_output(['ffmpeg','-v','error','-i',str(video),'-vf','select='+selection+',scale=320:240','-vsync','0','-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
 frames=np.frombuffer(raw,np.uint8).reshape(len(chosen),240,320,3)
 sheet=Image.new('RGB',(1280,80+260*((len(chosen)+3)//4)),'white');draw=ImageDraw.Draw(sheet)
 draw.text((8,8),row['review_id']+' | '+row['task']+' | randomized',fill='black')
 for index,line in enumerate(textwrap.wrap(row['instruction'],160)):draw.text((8,28+15*index),line,fill='black')
 for index,(frame,step) in enumerate(zip(frames,chosen)):
  left=index%4*320;top=80+index//4*260
  draw.text((left+4,top),'step '+str(step),fill='black')
  sheet.paste(Image.fromarray(frame),(left,top+20))
 path=root/(row['review_id']+'.jpg');sheet.save(path,quality=85)
 records.append(dict(review_id=row['review_id'],row=row,steps=chosen,video_sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
(root/'index.json').write_text(json.dumps(records,indent=2))
print(json.dumps(dict(root=str(root),episodes=len(records))))
'''
command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',args.host,args.python,'-']
result=subprocess.run(command,input=script,text=True,capture_output=True,timeout=240)
if result.returncode:raise RuntimeError(result.stderr)
print(result.stdout)
archive=subprocess.check_output(['ssh','-o','BatchMode=yes',args.host,'tar','-C',remote_root,'-cf','-','.'],timeout=90)
out=directory/'visual_samples';out.mkdir(exist_ok=False)
with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
    for member in tar.getmembers():
        assert member.isdir() or (member.isfile() and '/' not in member.name.removeprefix('./'))
    tar.extractall(out)
print(str(out))
