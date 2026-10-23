import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import evaluate as m


class TeamUtilitiesTests(unittest.TestCase):
    def test_corrupt_cached_file_is_not_silently_replaced(self):
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t)/'source', Path(t)/'cache'
            src.write_bytes(b'right'); dst.write_bytes(b'wrong')
            item = {'bytes':5,'sha256':hashlib.sha256(b'right').hexdigest()}
            with self.assertRaises(ValueError): m.copy_verified(src,dst,item)
            self.assertEqual(dst.read_bytes(), b'wrong')

    def test_verified_cache_resume_does_not_require_source(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'cache';p.write_bytes(b'valid')
            m.copy_verified(Path(t)/'absent',p,{'bytes':5,'sha256':m.digest(p)})

    def snapshot(self, t, step=500):
        d=Path(t);(d/'adapter_model.pt').write_bytes(b'test-adapter')
        (d/'provenance.json').write_text(json.dumps({'optimizer_step':step}))
        manifest={'files':{n:{'bytes':(d/n).stat().st_size,'sha256':m.digest(d/n)} for n in ['adapter_model.pt','provenance.json']}}
        (d/'snapshot_manifest.json').write_text(json.dumps(manifest))
        (d/'COMPLETE.json').write_text(json.dumps({'snapshot_manifest_sha256':m.digest(d/'snapshot_manifest.json')}))
        return d

    def test_snapshot_chain_tampering_detected(self):
        with tempfile.TemporaryDirectory() as t:
            d=self.snapshot(t)
            with patch.object(m,'ADAPTER',m.digest(d/'adapter_model.pt')):
                self.assertIn('COMPLETE.json',m.snapshot_files(d))
                (d/'provenance.json').write_text('{"optimizer_step": 15}')
                with self.assertRaises(ValueError):m.snapshot_files(d)

    def test_wrong_checkpoint_rejected_even_with_valid_checksums(self):
        with tempfile.TemporaryDirectory() as t:
            d=self.snapshot(t,15)
            with patch.object(m,'ADAPTER',m.digest(d/'adapter_model.pt')):
                with self.assertRaisesRegex(ValueError,'Wrong checkpoint'):m.snapshot_files(d)

    def test_restore_protects_existing_root(self):
        with tempfile.TemporaryDirectory() as t, patch.object(m,'ROOT',Path(t)):
            (Path(t)/'baseline').write_text('preserve')
            with self.assertRaisesRegex(RuntimeError,'already exists'):m.restore(SimpleNamespace(cache=Path(t)/'cache'))
            self.assertEqual((Path(t)/'baseline').read_text(),'preserve')

    def test_switch_shards_refused_before_selection_overwrite(self):
        with tempfile.TemporaryDirectory() as t, patch.object(m,'ROOT',Path(t)):
            root=Path(t);(root/'team_prepared.json').write_text('{"status":"PASS"}')
            out=root/'results/g4_step500_gt_c2r50x10_v1';out.mkdir(parents=True)
            (out/'summary.json').write_text('{"selection_sha256":"other"}')
            (root/'selection.json').write_text('original')
            with self.assertRaisesRegex(RuntimeError,'different shard'):m.run(SimpleNamespace(shard=0))
            self.assertEqual((root/'selection.json').read_text(),'original')

    def test_four_shards_cover_exact_master_slots(self):
        master=json.loads((m.GT/'selection.json').read_text());seen={};all_slots=set()
        for i in range(4):
            plan=json.loads((m.GT/f'selection_shard{i}.json').read_text())
            for e in plan['episodes']:
                key=(e['task'],e['task_episode']);self.assertNotIn(key,all_slots);all_slots.add(key);seen[key]=e
        self.assertEqual(len(all_slots),500)
        self.assertEqual(seen,{(e['task'],e['task_episode']):e for e in master['episodes']})



class RestoreIntegrationTests(unittest.TestCase):
    def test_verified_fixture_restores_source_overlay_and_requires_snapshot_check(self):
        import io, tarfile, zipfile, subprocess
        with tempfile.TemporaryDirectory() as t:
            base=Path(t);root=base/'runtime';cache=base/'cache';here=base/'tools';repo=base/'repo';common=repo/'PrismWAMPort/evaluation';gt=common/'c2r500_gt'
            (cache/'private').mkdir(parents=True);here.mkdir();gt.mkdir(parents=True)
            (repo/'PrismWAMPort/adapter.py').write_text('pinned source')
            for name in ('verify_snapshot.py','gpu_render_preflight.py'):(common/name).write_text('# test helper')
            (gt/'run_robotwin_c2r.py').write_text('# current GT wrapper')
            archive=cache/'private/fixture.tar';payload=b'# old wrapper'
            with tarfile.open(archive,'w') as tar:
                info=tarfile.TarInfo('run_robotwin_c2r.py');info.size=len(payload);tar.addfile(info,io.BytesIO(payload))
                info=tarfile.TarInfo('robotwin');info.type=tarfile.DIRTYPE;info.mode=0o755;tar.addfile(info)
            item={'file':archive.name,'bytes':archive.stat().st_size,'sha256':m.digest(archive)}
            (here/'private_assets.json').write_text(json.dumps({'files':[item]}))
            weights=cache/'weights/TianxingChen/RoboTwin2.0';weights.mkdir(parents=True);files=[]
            for name in ('embodiments','objects','background_texture'):
                z=weights/f'{name}.zip'
                with zipfile.ZipFile(z,'w') as f:f.writestr(f'{name}/fixture.txt','asset')
                files.append({'file':z.name,'bytes':z.stat().st_size,'sha256':m.digest(z)})
            (here/'frozen_assets500.json').write_text(json.dumps([{'repo':'TianxingChen/RoboTwin2.0','files':files}]))
            snapshot=cache/'snapshot500';snapshot.mkdir();TeamUtilitiesTests().snapshot(snapshot)
            real_run=subprocess.run;calls=[]
            def run(cmd,**kwargs):
                calls.append(cmd)
                if cmd[0]=='tar':return real_run(cmd,**kwargs)
                return subprocess.CompletedProcess(cmd,0)
            with patch.multiple(m,ROOT=root,HERE=here,REPO=repo,COMMON=common,GT=gt,ENV_ORDER=['fixture.tar'],ADAPTER=m.digest(snapshot/'adapter_model.pt')),patch.object(m.subprocess,'run',side_effect=run),patch.object(m.subprocess,'check_output',return_value='fixture-commit\n'),patch.object(m.shutil,'disk_usage',return_value=SimpleNamespace(free=100*1024**3)):
                m.restore(SimpleNamespace(cache=cache))
            self.assertEqual((root/'run_robotwin_c2r.py').read_text(),'# current GT wrapper')
            self.assertTrue((root/'weights/TianxingChen/RoboTwin2.0/objects.zip').is_symlink())
            self.assertTrue((root/'robotwin/assets/objects/fixture.txt').exists())
            self.assertTrue(any('--source' in c and str(root/'snapshot500') in c for c in calls))
            self.assertEqual(json.loads((root/'team_prepared.json').read_text())['status'],'PASS')

if __name__=='__main__': unittest.main()
