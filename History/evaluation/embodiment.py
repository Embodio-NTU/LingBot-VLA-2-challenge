"""Relocate two asset filenames into a private config view; no executor patch."""
import copy
import hashlib
import json
from pathlib import Path
import yaml


def prepare_view(source, output):
    source=Path(source).resolve();out=Path(output)
    out.mkdir(parents=True,exist_ok=False)
    proof={}
    for name in ['urdf','srdf','meshes']:
        if (source/name).exists():(out/name).symlink_to(source/name,target_is_directory=True)
    for arm in ['left','right']:
        name=f'curobo_{arm}.yml';original=yaml.safe_load((source/name).read_text());relocated=copy.deepcopy(original)
        kin=relocated['robot_cfg']['kinematics']
        old={key:kin[key] for key in ['urdf_path','collision_spheres']}
        for key,value in old.items():
            suffix='urdf/'+Path(value).name if key=='urdf_path' else Path(value).name
            target=source/suffix
            if not target.is_file():raise FileNotFoundError(target)
            kin[key]=str(target)
        check=copy.deepcopy(relocated)
        check['robot_cfg']['kinematics'].update(old)
        if check!=original:raise ValueError('Relocation changed non-path planner configuration')
        (out/name).write_text(yaml.safe_dump(relocated,sort_keys=False))
        proof[name]=dict(original_sha256=hashlib.sha256((source/name).read_bytes()).hexdigest(),
                         resolved_sha256=hashlib.sha256((out/name).read_bytes()).hexdigest(),
                         path_replacements={key:dict(old=old[key],new=kin[key]) for key in old},
                         all_non_path_values_identical=True)
    (out/'relocation.json').write_text(json.dumps(proof,indent=2)+'\n')
    return out
