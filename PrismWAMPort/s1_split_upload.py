"""Upload only verified compact v2 bundles; completion marker is always last.

Uses an existing rclone remote and explicit Drive parent. No credential setup,
permissions changes, deletion, checkpoint conversion or training controls.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
from s1_logic import sha256
from s1_elastic import atomic_json
from s1_split_bundle import verify_base, verify_bundle


def inventory(source):
    result = {}
    for path in Path(source).iterdir():
        if path.is_symlink() or not path.is_file():
            raise ValueError('Transport directory must contain only ordinary files')
        h = hashlib.md5()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
        result[path.name] = {'bytes':path.stat().st_size,'sha256':sha256(path),'md5':h.hexdigest()}
    if sum(x['bytes'] for x in result.values()) > 50*1024**2:
        raise ValueError('Refuse payload over 50 MiB: full-weight uploads are prohibited here')
    return result


def upload_directory(source, destination, marker, call, inventory_fn=inventory):
    """An injectable rclone caller permits exact protocol tests without Drive."""
    source=Path(source);expected=inventory_fn(source)
    if marker not in expected:raise ValueError('Missing local completion marker')
    call('mkdir',destination)
    def listing():
        rows=json.loads(call('lsjson',destination,'--files-only','--hash'))
        if len({r['Name'] for r in rows})!=len(rows):raise ValueError('Duplicate remote names')
        return {r['Name']:{'bytes':r['Size'],'md5':r.get('Hashes',{}).get('md5')} for r in rows}
    existing=listing()
    # Never overwrite a mismatched existing payload, even in a partial upload.
    for name,item in existing.items():
        if name not in expected or any(item[k]!=expected[name][k] for k in ('bytes','md5')):
            raise ValueError('Existing remote payload differs: '+name)
    def verify(include_marker):
        actual=listing();wanted=set(expected) if include_marker else set(expected)-{marker}
        if set(actual)!=wanted:raise ValueError('Remote exact inventory mismatch')
        if any(actual[n][k]!=expected[n][k] for n in wanted for k in ('bytes','md5')):
            raise ValueError('Remote size/hash mismatch')
    if marker not in existing:
        call('copy',source,destination,'--exclude',marker,'--checksum','--immutable')
        verify(False)
        call('copyto',source/marker,destination+'/'+marker,'--checksum','--immutable')
    verify(True)
    return {'destination':destination,'completed_time':time.time(),'files':expected,
            'bytes':sum(x['bytes'] for x in expected.values()),
            'completion_marker_uploaded_last':True,'already_complete_verified':marker in existing,
            'checks':['local SHA256','exact remote count/names/size','remote MD5','marker readback']}


def main():
    p=argparse.ArgumentParser()
    for name in ('base','rclone','drive-parent','expected-run-id','receipt'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--checkpoint',help='Optional staged compact checkpoint; omit for shared base')
    a=p.parse_args();base=Path(a.base);bm=verify_base(base)
    if bm['run_id']!=a.expected_run_id:raise ValueError('Wrong run')
    folder='port_v2_'+a.expected_run_id
    if a.checkpoint:
        manifest,_=verify_bundle(base,Path(a.checkpoint))
        if manifest['step']%100:raise ValueError('Remote uploads are 100-update milestones only')
        source=Path(a.checkpoint);suffix=f"checkpoint_{manifest['step']:08d}";marker='COMPLETE.json'
    else:source=base;suffix='run_base';marker='BASE_COMPLETE.json'
    def call(*args):
        result=subprocess.run([a.rclone,*map(str,args),'--drive-root-folder-id',a.drive_parent,
            '--contimeout','20s','--timeout','2m','--retries','2','--transfers','2'],
            capture_output=True,text=True,timeout=600,check=True)
        return result.stdout
    base_receipt=upload_directory(base,'drive:'+folder+'/run_base','BASE_COMPLETE.json',call)
    receipt=(base_receipt if not a.checkpoint else
             upload_directory(source,'drive:'+folder+'/'+suffix,marker,call))
    receipt.update(run_id=bm['run_id'],base_sha256=bm['base_sha256'])
    atomic_json(Path(a.receipt),receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
