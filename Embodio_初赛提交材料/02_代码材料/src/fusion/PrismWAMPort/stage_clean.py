"""Resumable, pinned legacy clean archives; safe, non-overwriting extraction."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import time
import urllib.request
import zipfile


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def stage(item, manifest, root):
    final=root/item['path']; final.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic(); transferred=0
    if final.exists():
        if final.stat().st_size!=item['size'] or sha(final)!=item['sha256']:
            raise ValueError('Existing archive failed hash; preserved: '+str(final))
    else:
        partial=final.with_suffix(final.suffix+'.partial')
        url=f"https://huggingface.co/datasets/{manifest['repository']}/resolve/{manifest['revision']}/{item['path']}?download=true"
        for attempt in range(8):
            offset=partial.stat().st_size if partial.exists() else 0
            if offset==item['size']: break
            request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
            try:
                with urllib.request.urlopen(request,timeout=120) as response:
                    if offset and (response.status!=206 or not response.headers.get('Content-Range','').startswith(f'bytes {offset}-')):
                        raise RuntimeError('Server did not honor resume; partial preserved')
                    with open(partial,'ab' if offset else 'wb') as f:
                        for block in iter(lambda:response.read(4*1024*1024),b''):
                            f.write(block); transferred+=len(block)
                if partial.stat().st_size==item['size']: break
            except Exception as error:
                print(json.dumps({'task':item['task'],'retry':attempt,'error':str(error)}),flush=True)
                if attempt==7: raise
                time.sleep(min(2**attempt,30))
        if partial.stat().st_size!=item['size'] or sha(partial)!=item['sha256']:
            raise ValueError('Downloaded archive failed hash; partial preserved')
        os.rename(partial,final)
    destination=root/'extracted'/item['task']; destination.mkdir(parents=True,exist_ok=True)
    members=[]
    with zipfile.ZipFile(final) as archive:
        bad=archive.testzip()
        if bad: raise ValueError('ZIP CRC failed: '+bad)
        for info in archive.infolist():
            path=PurePosixPath(info.filename)
            if path.is_absolute() or '..' in path.parts or (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Unsafe archive member')
            output=destination.joinpath(*path.parts)
            if info.is_dir(): output.mkdir(parents=True,exist_ok=True); continue
            output.parent.mkdir(parents=True,exist_ok=True)
            if output.exists():
                with archive.open(info) as source:
                    expected=hashlib.sha256(source.read()).hexdigest()
                if output.stat().st_size!=info.file_size or sha(output)!=expected:
                    raise ValueError('Existing extracted file differs: '+str(output))
            else:
                pending=output.with_name(output.name+'.extracting')
                if pending.exists():
                    # Preserve incomplete attempts, rather than overwrite them.
                    pending=pending.with_name(pending.name+f'.{time.time_ns()}')
                with archive.open(info) as source,open(pending,'xb') as target:
                    for chunk in iter(lambda:source.read(8*1024*1024),b''): target.write(chunk)
                os.rename(pending,output)
            if output.suffix in ('.hdf5','.json'):
                members.append({'path':str(output.relative_to(root)),'sha256':sha(output),'bytes':output.stat().st_size})
    receipt={'task':item['task'],'archive_sha256':item['sha256'],'archive_bytes':item['size'],
             'downloaded_bytes_this_run':transferred,'elapsed_s':time.monotonic()-start,'members':members}
    out=root/'receipts';out.mkdir(exist_ok=True)
    (out/(item['task']+'.json')).write_text(json.dumps(receipt,indent=2))
    print(json.dumps({k:v for k,v in receipt.items() if k!='members'}),flush=True)
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--root',required=True)
    p.add_argument('--workers',type=int,default=3);p.add_argument('--tasks',nargs='*');args=p.parse_args()
    manifest=json.loads(Path(args.manifest).read_text());root=Path(args.root)
    assert manifest['revision']=='3dc3b798668feb99ac61cc9086d84cbcc3d79186'
    items=[x for x in manifest['archives'] if not args.tasks or x['task'] in args.tasks]
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(stage,x,manifest,root) for x in items]
        receipts=[f.result() for f in concurrent.futures.as_completed(futures)]
    report={'revision':manifest['revision'],'tasks':len(receipts),'elapsed_s':time.monotonic()-start,
            'verified_archive_bytes':sum(x['archive_bytes'] for x in receipts),
            'downloaded_bytes':sum(x['downloaded_bytes_this_run'] for x in receipts)}
    (root/f'stage_complete_{time.time_ns()}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
