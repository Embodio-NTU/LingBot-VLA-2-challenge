"""V3 model-shard transport: exact inference reconstruction, NOT optimizer resume.

Full local checkpoints retain Adam/sampler/RNG. Remote milestone packages contain
only changed model masters plus schedule/provenance; immutable frozen assets are
referenced once in run_base. This avoids uploading the ~54GB full resume state.
"""
import argparse,hashlib,json,math,os,re,subprocess
from pathlib import Path
from s1_elastic import CheckpointStore,atomic_json
from s1_logic import sha256
from s1_split_bundle import create_base,verify_base,copy_file,seal,verify_files
from s1_split_v3 import FORMAT,INDEX,read_state

PACKAGE_FORMAT='port_v3_inference_shards_v1'
MARKER='INFERENCE_COMPLETE.json'
MAX_MODEL_BYTES=20*1024**3


def stage(run,checkpoint,out):
    store=CheckpointStore(run);manifest=store.verify(checkpoint)
    if store.format!=FORMAT:raise ValueError('Require full-prefix v3 sharded source')
    checkpoint=Path(checkpoint);out=Path(out)
    index=json.loads((checkpoint/INDEX).read_text())
    out.mkdir(parents=True,exist_ok=False)
    for name in [INDEX,'runtime.pt',*index['model']['files']]:
        # Copy verified immutable bytes; never serialize or quantize model values.
        copy_file(checkpoint/name,out/name)
    copy_file(checkpoint/'manifest.json',out/'source_checkpoint_manifest.json')
    copy_file(checkpoint/'COMPLETE.json',out/'source_checkpoint_COMPLETE.json')
    seal(out,'inference_manifest.json',MARKER,{'format':PACKAGE_FORMAT,'run_id':store.run_id,
        'step':manifest['step'],'source_checkpoint':checkpoint.name,'base_sha256':manifest['base_sha256'],
        'all_model_masters_included':True,'optimizer_included':False,'rank_rng_included':False,
        'exact_training_resume':False,'recovery':'Inference reconstruction only. Exact resume requires local Adam and rank RNG shards.'})
    return json.loads((out/'inference_manifest.json').read_text())


def verify(base,package):
    base=Path(base);package=Path(package);bm=verify_base(base)
    manifest=json.loads((package/'inference_manifest.json').read_text());marker=json.loads((package/MARKER).read_text())
    if (bm['format']!='port_v3_shared_base_v1' or manifest['format']!=PACKAGE_FORMAT
            or manifest['run_id']!=bm['run_id'] or manifest['base_sha256']!=bm['base_sha256']
            or marker['manifest_sha256']!=sha256(package/'inference_manifest.json')
            or manifest['exact_training_resume'] or manifest['optimizer_included'] or manifest['rank_rng_included']
            or not manifest['all_model_masters_included']):
        raise ValueError('Inference package identity/type mismatch')
    verify_files(package,manifest['files'])
    source=json.loads((package/'source_checkpoint_manifest.json').read_text())
    complete=json.loads((package/'source_checkpoint_COMPLETE.json').read_text())
    index=json.loads((package/INDEX).read_text())
    required={INDEX,'runtime.pt','source_checkpoint_manifest.json','source_checkpoint_COMPLETE.json',*index['model']['files']}
    if set(manifest['files'])!=required or set(p.name for p in package.iterdir())!=required|{'inference_manifest.json',MARKER}:
        raise ValueError('Unexpected inference payload; optimizer uploads prohibited')
    if (source['format']!=FORMAT or source['run_id']!=bm['run_id'] or source['step']!=manifest['step']
            or source['base_sha256']!=bm['base_sha256'] or complete['manifest_sha256']!=sha256(package/'source_checkpoint_manifest.json')):
        raise ValueError('Source checkpoint binding mismatch')
    for name in (INDEX,'runtime.pt',*index['model']['files']):
        if manifest['files'][name]!=source['files'][name]:raise ValueError('Model shard changed from local checkpoint')
    if sum(x['bytes'] for x in manifest['files'].values())>MAX_MODEL_BYTES:
        raise ValueError('Unexpected inference size; refuse full resume payload')
    return manifest,source


def merge(base,package,out):
    manifest,source=verify(base,package);package=Path(package)
    state=read_state(package,source,model_only=True)
    from s1_export_snapshot import export_verified_state
    provenance=export_verified_state(Path(base)/'base.json',package/'source_checkpoint_manifest.json',
        package/'source_checkpoint_COMPLETE.json',state,Path(out),manifest['source_checkpoint'])
    return {'status':'EXACT_INFERENCE_SNAPSHOT_RECONSTRUCTED','run_id':manifest['run_id'],
            'step':manifest['step'],'gain':state['inference']['gain'],'prefix_included':True,
            'exact_training_resume':False,'snapshot':str(Path(out).resolve()),'provenance':provenance}


def model_inventory(source):
    source=Path(source);items={}
    for path in source.iterdir():
        if path.is_symlink() or not path.is_file():raise ValueError('Nonordinary transport payload')
        if not (re.fullmatch(r'model_\d{5}\.pt',path.name) or path.name in (INDEX,'runtime.pt','source_checkpoint_manifest.json',
                'source_checkpoint_COMPLETE.json','inference_manifest.json',MARKER)):
            raise ValueError('Refuse non-model upload: '+path.name)
        h=hashlib.md5()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
        items[path.name]={'bytes':path.stat().st_size,'sha256':sha256(path),'md5':h.hexdigest()}
    if sum(x['bytes'] for x in items.values())>MAX_MODEL_BYTES:raise ValueError('Model payload exceeds20GiB')
    return items


def upload(base,package,rclone,parent,expected_run,receipt):
    bm=verify_base(base)
    if bm['format']!='port_v3_shared_base_v1' or bm['run_id']!=expected_run:raise ValueError('Wrong v3 shared base')
    from s1_split_upload import upload_directory
    folder='port_v3_'+expected_run
    def call(*args):
        return subprocess.run([str(rclone),*map(str,args),'--drive-root-folder-id',parent,'--contimeout','20s',
            '--timeout','2m','--retries','2','--transfers','2'],capture_output=True,text=True,timeout=7200,check=True).stdout
    result=upload_directory(base,'drive:'+folder+'/run_base','BASE_COMPLETE.json',call)
    if package:
        manifest,_=verify(base,package)
        if manifest['step']%100:raise ValueError('Only100-update remote milestones')
        result=upload_directory(package,f"drive:{folder}/inference_{manifest['step']:08d}",MARKER,call,inventory_fn=model_inventory)
        result.update(step=manifest['step'],exact_training_resume=False,optimizer_included=False)
    result.update(run_id=expected_run,drive_parent_id=parent)
    folders=json.loads(call('lsjson','drive:','--dirs-only'))
    matches=[f for f in folders if f['Name']==folder]
    if len(matches)!=1:raise ValueError('Drive run folder not unique')
    result['drive_run_folder_id']=matches[0]['ID'];atomic_json(receipt,result)
    return result


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('stage')
    for n in ('run','checkpoint','out'):a.add_argument('--'+n,required=True)
    a=sub.add_parser('merge')
    for n in ('base','package','out'):a.add_argument('--'+n,required=True)
    a=sub.add_parser('upload')
    for n in ('base','rclone','drive-parent','expected-run-id','receipt'):a.add_argument('--'+n,required=True)
    a.add_argument('--package')
    args=p.parse_args()
    if args.command=='stage':result=stage(args.run,args.checkpoint,args.out)
    elif args.command=='merge':result=merge(args.base,args.package,args.out)
    else:result=upload(args.base,args.package,args.rclone,args.drive_parent,args.expected_run_id,args.receipt)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
