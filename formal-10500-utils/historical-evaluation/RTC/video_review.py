"""Make timestamped camera contact sheets without changing source videos."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def render(video, output, count=24, start=0, end=None):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    path = Path(video)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8*1024*1024), b''):
            h.update(part)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError('Video unavailable')
    frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    end = frames-1 if end is None else min(end,frames-1)
    if end < start or fps <= 0:
        raise ValueError('Empty frame range or missing FPS')
    indices = np.unique(np.rint(np.linspace(start,end,min(count,end-start+1))).astype(int))
    sheets = []
    for name in ('head','left_wrist','right_wrist'):
        sheet = Image.new('RGB',(4*320,math.ceil(len(indices)/4)*262),'white')
        sheets.append((name,sheet,ImageDraw.Draw(sheet)))
    for i,index in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(index))
        ok,frame = cap.read()
        if not ok:
            raise ValueError(f'Missing frame {index}')
        frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        width = frame.shape[1]//3
        for side,(_,sheet,draw) in enumerate(sheets):
            panel=Image.fromarray(frame[:,side*width:(side+1)*width]).resize((320,240))
            x,y=(i%4)*320,(i//4)*262
            sheet.paste(panel,(x,y))
            draw.text((x+3,y+242),f'frame/step {index} | {index/fps:.2f}s',(0,0,0))
    cap.release()
    for name,sheet,_ in sheets:
        sheet.save(root/(name+'.jpg'),quality=90)
    with (root/'manifest.json').open('x') as f:
        json.dump(dict(video=str(path),video_sha256=h.hexdigest(),frames=frames,fps=fps,
                  selected_frames=indices.tolist(),note='Video time is high-level action frame/20; not simulation time. Uniform sheets are triage; dense intervals required for ambiguous reversals.'),f,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--video',required=True);p.add_argument('--output',required=True)
    p.add_argument('--count',type=int,default=24);p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int)
    a=p.parse_args();render(a.video,a.output,a.count,a.start,a.end)
