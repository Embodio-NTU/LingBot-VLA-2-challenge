import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from History.evaluation.node_queue import node_workers
from History.evaluation.plan import main,placements
from History.evaluation.statistics import C_TASKS


class FrozenPlacement(unittest.TestCase):
    def test_repartition_preserves_all_960_episode_identities(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            seeds={s:{t:list(range(30)) for t in C_TASKS} for s in ('clean','randomized')}
            manifest=root/'manifest.json';manifest.write_text(json.dumps(dict(seeds=seeds)))
            for setting,tasks in seeds.items():
                for task,values in tasks.items():
                    target=root/'cases'/setting/task;target.mkdir(parents=True)
                    for seed in values:(target/f'{seed:03d}.json').write_text(json.dumps(dict(seed=seed,status='valid')))
            models=[dict(label='history10k',has_history=True),dict(label='control10k',has_history=False)]
            model_file=root/'models.json';model_file.write_text(json.dumps(models))
            allocation=dict(history10k=[dict(hostname='h1',gpus=list(range(8))),dict(hostname='h2',gpus=list(range(8)))],
                            control10k=[dict(hostname='c1',gpus=list(range(8))),dict(hostname='c2',gpus=[0,1,2,3,5,6,7])])
            placement=root/'placement.json';placement.write_text(json.dumps(allocation))
            args=argparse.Namespace(output=str(root/'single'),manifest=str(manifest),
                sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),cases=str(root/'cases'),models=str(model_file),
                phase='C',tasks=None,modes='normal',k='20,35',start_index=10,episodes=20,gpus=8,placement=None)
            main(args);args.output=str(root/'cluster');args.placement=str(placement);main(args)
            single=json.loads((root/'single/plan.json').read_text());cluster=json.loads((root/'cluster/plan.json').read_text())
            def jobs(plan):return sorted([r for w in plan['workers'].values() for r in w['jobs']],key=lambda r:r['id'])
            self.assertEqual(jobs(single),jobs(cluster));self.assertEqual(len(jobs(cluster)),960)
            self.assertEqual(len({r['id'] for r in jobs(cluster)}),960)
            self.assertEqual(single['cases'],cluster['cases']);self.assertEqual(len(cluster['workers']),31)
            self.assertEqual(single['episode_timeout_seconds'],7200)
            self.assertEqual(cluster['episode_timeout_seconds'],7200)
            selected=set()
            for model,nodes in allocation.items():
                for node in nodes:
                    workers=node_workers(cluster,model,node['hostname'])
                    self.assertEqual({w['gpu'] for w in workers.values()},set(node['gpus']))
                    self.assertFalse(selected&set(workers));selected.update(workers)
            self.assertEqual(selected,set(cluster['workers']))
            with self.assertRaisesRegex(ValueError,'this node'):node_workers(cluster,'history10k','c1')

    def test_conflicting_models_cannot_share_physical_gpu(self):
        models=[dict(label='history'),dict(label='control')]
        allocation=dict(history=[dict(hostname='node',gpus=[0,1])],control=[dict(hostname='node',gpus=[2,3])])
        self.assertEqual(len(placements(models,allocation,8)['history']),2)
        bad=deepcopy(allocation);bad['control'][0]['gpus']=[1,2]
        with self.assertRaisesRegex(ValueError,'physical GPU'):placements(models,bad,8)
        bad=deepcopy(allocation);bad['history'][0]['gpus']=[0,0]
        with self.assertRaisesRegex(ValueError,'physical GPU'):placements(models,bad,8)
        with self.assertRaisesRegex(ValueError,'exactly'):placements(models,{'history':allocation['history']},8)


if __name__=='__main__':unittest.main()
