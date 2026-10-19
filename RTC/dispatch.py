"""Create private immutable node runs from one frozen job list (SSH metadata only)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

DENY_HOSTS={'b6','b7','lyg2112','lyg2120','fht-al','yry-share-a100-6','yry-share-a100-7'}
DENY_NAMES={'lyg2112','lyg2120','lyg2111'}  # a7 is reserved by the history route.


def ssh(host, script):
    return subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',host,script],text=True)


def launch(jobs_path, nodes_path, output, code_root):
    root=Path(output).resolve();root.mkdir(parents=True,exist_ok=False)
    nodes=json.loads(Path(nodes_path).read_text());jobs=json.loads(Path(jobs_path).read_text())
    if not jobs or not nodes:raise ValueError('Empty jobs/nodes')
    config_keys=('checkpoint','beta','alpha','d')
    if any(len({j[k] for j in jobs})!=1 for k in config_keys):
        raise ValueError('One server configuration required per dispatch')
    identities=[]
    preflights=[]
    for n in nodes:
        host=n['host']
        if host.lower() in DENY_HOSTS:raise ValueError('Forbidden remote')
        name=ssh(host,'hostname').strip()
        if name!=n['hostname'] or name in DENY_NAMES or name in identities:
            raise ValueError('Unexpected, forbidden or duplicate machine')
        identities.append(name)
        usage=ssh(host,'nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits')
        memory={int(i):int(m) for i,m in (line.split(',') for line in usage.splitlines())}
        gpus=n['config']['gpus']
        if not gpus or len(set(gpus))!=len(gpus) or any(not 1<=g<=7 or memory[g]>100 for g in gpus):
            raise ValueError(f'{host} requested GPUs not idle: {memory}')
        disk=int(ssh(host,"df -B1 --output=avail /var/tmp | tail -1").strip())
        if disk<10*1024**3:raise ValueError(f'{host} insufficient local disk')
        coordination=ssh(host,'cat /mnt/cyh/lingbot-coord/resources.md')
        preflights.append(dict(host=host,hostname=name,memory_mib=memory,free_bytes=disk,
                              coordination=coordination))
    (root/'preflights.json').write_text(json.dumps(preflights,indent=2))
    original=Path(jobs_path).read_bytes();(root/'jobs.json').write_bytes(original)
    (root/'nodes.json').write_bytes(Path(nodes_path).read_bytes())
    with tarfile.open(root/'code.tar','w') as archive:
        for f in sorted((Path(code_root)/'RTC').rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':
                archive.add(f,arcname=str(f.relative_to(code_root)))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    slots=[(i,g) for i,n in enumerate(nodes) for g in n['config']['gpus']]
    assignment=[[] for _ in nodes]
    for i,job in enumerate(jobs):assignment[slots[i%len(slots)][0]].append(job)
    records=[]
    for i,node in enumerate(nodes):
        own=root/node['host'];own.mkdir()
        remote='/var/tmp/chenyuhong/rtc-'+stamp+'-'+root.name
        cfg=dict(node['config'],code=remote,**{k:jobs[0][k] for k in config_keys})
        (own/'node.json').write_text(json.dumps(cfg,indent=2))
        (own/'jobs.json').write_text(json.dumps(assignment[i],indent=2))
        records.append(dict(host=node['host'],hostname=node['hostname'],run=remote,
                            jobs=len(assignment[i]),gpus=cfg['gpus']))
    (root/'dispatch.json').write_text(json.dumps(dict(created_utc=stamp,nodes=records,
        jobs_sha256=hashlib.sha256(original).hexdigest(),
        code_sha256=hashlib.sha256((root/'code.tar').read_bytes()).hexdigest()),indent=2))
    def submit(record):
        host,remote=record['host'],record['run'];own=root/host
        ssh(host,'mkdir '+shlex.quote(remote))
        with (root/'code.tar').open('rb') as stream:
            subprocess.run(['ssh',host,'tar xf - -C '+shlex.quote(remote)],stdin=stream,check=True)
        subprocess.run(['scp',str(own/'node.json'),str(own/'jobs.json'),host+':'+remote+'/'],check=True)
        command=f'PYTHONPATH={shlex.quote(remote)} PYTHONDONTWRITEBYTECODE=1 python3 -B -u -m RTC.node_worker --run {shlex.quote(remote)}'
        ssh(host,f'nohup bash -c {shlex.quote(command)} > {shlex.quote(remote)}.log 2>&1 < /dev/null &')
    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        list(pool.map(submit,records))
    print(json.dumps(records))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('jobs','nodes','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--code-root',default=str(Path(__file__).resolve().parents[1]))
    a=p.parse_args();launch(a.jobs,a.nodes,a.output,a.code_root)
