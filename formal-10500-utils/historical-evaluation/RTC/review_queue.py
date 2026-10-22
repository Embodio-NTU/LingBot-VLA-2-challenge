"""Prepare camera sheets for unreviewed failures; never assigns video labels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

from RTC.classify import load_labels, merge


def prepare(exports, labels, rubric, nodes, output, limit=12, count=24, corrections=()):
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    exports=[json.loads(Path(p).read_text()) for p in exports]
    rows=[r for e in exports for r in e['rows']]
    reviewed=load_labels(labels, corrections)
    rubric_sha=hashlib.sha256(Path(rubric).read_bytes()).hexdigest()
    remaining=[r for r in merge(rows,reviewed,rubric_sha) if r['review_state']=='unreviewed']
    # Stable pseudo-blind order independent of condition and success details.
    for r in remaining:
        r['review_id']=hashlib.sha256((r['hostname']+'\0'+r['source_result']).encode()).hexdigest()[:16]
    remaining.sort(key=lambda r:r['review_id'])
    selected=remaining[:limit] if limit else remaining
    hosts={n['hostname']:n for n in json.loads(Path(nodes).read_text())}
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    by_host={}
    for r in selected:by_host.setdefault(r['hostname'],[]).append(r)
    source=Path(__file__).with_name('video_review.py').read_text().split("if __name__=='__main__':")[0]
    def fetch(entry):
        hostname, items=entry;node=hosts[hostname];host=node['host']
        remote='/var/tmp/chenyuhong/rtc-video-review-'+stamp
        script=source+'\nroot=Path('+repr(remote)+');root.mkdir(exist_ok=False)\n'
        script+='items='+repr(items)+'\n'
        script+='''
for r in items:
    result=Path(r['source_result'])
    if hashlib.sha256(result.read_bytes()).hexdigest()!=r['source_sha256']:
        raise ValueError('Source result changed')
    video=Path(r['job_dir'])/'artifacts/three_views.mp4'
    out=root/r['review_id']
    render(video,out,count=COUNT)
    manifest=json.loads((out/'manifest.json').read_text())
    artifact=json.loads((video.parent/'manifest.json').read_text())
    frozen=next(f for f in artifact['files'] if f['path']=='three_views.mp4')
    if manifest['video_sha256']!=frozen['sha256']:
        raise ValueError('Frozen video changed')
'''.replace('COUNT',str(count))
        python=node['config']['model_env']+'/bin/python'
        subprocess.run(['ssh','-o','BatchMode=yes',host,shlex.quote(python)+' -B -'],
                       input=script.encode(),check=True,timeout=300)
        for r in items:
            subprocess.run(['scp','-rq',host+':'+remote+'/'+r['review_id'],str(root)+'/'],
                           check=True,timeout=120)
        return dict(host=host,hostname=hostname,remote=remote,count=len(items))
    with ThreadPoolExecutor(max_workers=max(1,len(by_host))) as pool:
        locations=list(pool.map(fetch,by_host.items()))
    public=[]
    for r in selected:
        m=json.loads((root/r['review_id']/'manifest.json').read_text())
        public.append(dict(review_id=r['review_id'],task=r['task'],
            video_sha256=m['video_sha256'],rubric_sha256=rubric_sha,
            failure_class=None,uncertain=False,timestamps=[],evidence='',
            sheets=[str(root/r['review_id']/(s+'.jpg')) for s in ('head','left_wrist','right_wrist')]))
    for name,value in (('private.json',selected),('review.json',public),('sources.json',locations)):
        with (root/name).open('x') as f:json.dump(value,f,indent=2)
    print(json.dumps(dict(output=str(root),selected=len(selected),remaining=len(remaining))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--exports',nargs='+',required=True);p.add_argument('--labels',nargs='*',default=[])
    p.add_argument('--corrections',nargs='*',default=[])
    for key in ('rubric','nodes','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--limit',type=int,default=12);p.add_argument('--count',type=int,default=24)
    a=p.parse_args();prepare(a.exports,a.labels,a.rubric,a.nodes,a.output,a.limit,a.count,a.corrections)
