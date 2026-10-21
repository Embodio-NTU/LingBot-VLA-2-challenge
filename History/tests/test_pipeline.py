import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from History.pipeline import Pipeline


class PipelineSafety(unittest.TestCase):
    def test_9k_export_label_tracks_the_registered_stop(self):
        with tempfile.TemporaryDirectory() as root:
            config=dict(root='/newrun',repo='/immutable',source='/source',model_env='/env',stop_step=9000,
                        nodes=dict(history=dict(alias='history-node'),control=dict(alias='control-node')))
            pipeline=Pipeline(config,Path(root)/'status.json')
            pipeline.s['jobs']['export_history']=dict(output='/new9k')
            self.assertEqual(pipeline.model('history')['label'],'history9k')
            self.assertEqual(pipeline.stop_step,9000)

    def pipeline(self,root):
        config=dict(root='/newrun',repo='/immutable',source='/source',model_env='/env',
                    nodes=dict(history=dict(alias='history-node'),control=dict(alias='control-node')))
        return Pipeline(config,Path(root)/'status.json')

    def test_no_export_until_both_arms_finish(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root)
            with patch('History.pipeline.read',side_effect=[dict(status='complete'),dict(status='training')]):
                p.watch()
            self.assertEqual(p.s['stage'],'waiting_B')
            with patch('History.pipeline.read',side_effect=[dict(status='complete'),dict(status='complete')]):
                p.watch()
            self.assertEqual(p.s['stage'],'export')
            self.assertFalse(p.s['history_abandoned'])

    def test_recorded_failure_cannot_silently_resume(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root);p.s['needs_diagnosis']='worker port failure';p.save()
            with self.assertRaisesRegex(RuntimeError,'module-specific repair'):self.pipeline(root)

    def test_reused_control_c_requires_matching_export_and_frozen_seed(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root);p.c['overlap_reused_control_c']=True
            p.s['training']=dict(control=dict(status='complete',checkpoint='/old10k',provenance=dict(kind='reused_existing_baseline10k')))
            p.s['jobs']['export_control']=dict(output='/export')
            proof=dict(step=10000,export_tensor_exact_match=True,source='/old10k')
            seed=dict(manifest='/frozen')
            with patch('History.pipeline.read',return_value=None),patch.object(p,'start_cohort') as start:
                p.start_reused_control_c();start.assert_not_called()
            with patch('History.pipeline.read',return_value=proof),patch.object(p,'shared',return_value=seed),patch.object(p,'start_cohort') as start:
                p.start_reused_control_c();start.assert_called_once_with('C_control','C',[20,35],seed,arms=('control',))
                p.s['jobs']['C_control']=dict(root='/control');p.start_reused_control_c();self.assertEqual(start.call_count,1)

    def test_split_c_waits_for_both_groups_and_combines_roots(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root);p.s['stage']='C';p.s['jobs'].update(C=dict(root='/history'),C_control=dict(root='/control'))
            with patch.object(p,'finished',side_effect=[True,False]),patch.object(p,'report') as report:
                p.advance();report.assert_not_called()
            with patch.object(p,'finished',return_value=True),patch.object(p,'report',return_value=None) as report:
                p.advance();report.assert_called_once_with('C',['/history','/control'],['--select'])

    def test_drained_or_runtime_alarm_cohort_is_not_complete(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root);p.s['jobs']['C']=dict(health='/health')
            health=dict(all_attempted=True,all_workers_terminal=True,
                        groups=dict(h=dict(runtime_alarm=True,worker_errors=[],drain_requested=True)))
            with patch('History.pipeline.read',return_value=health):
                with self.assertRaisesRegex(RuntimeError,'fresh group rerun'):p.finished('C')

    def test_complete_healthy_episode_evidence_survives_queue_exit(self):
        with tempfile.TemporaryDirectory() as root:
            pipeline=self.pipeline(root)
            pipeline.s['jobs']['C']=dict(health='/health',queues=[dict(node='B6',output='/queue')])
            health=dict(all_attempted=True,all_workers_terminal=True,
                groups=dict(group=dict(runtime_alarm=False,worker_errors=[],drain_requested=False)))
            with patch('History.pipeline.read',return_value=health),patch('History.pipeline.still_running',return_value=False) as running:
                self.assertTrue(pipeline.finished('C'))
                running.assert_not_called()

    def test_multi_node_cohort_dispatches_each_model_only_to_its_slots(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root)
            p.c.update(nodes=dict(history=dict(alias='h1',hostname='host-h1'),control=dict(alias='c1',hostname='host-c1')),
                       eval_nodes=dict(history=[dict(alias='h1',hostname='host-h1',gpus=[0,1]),dict(alias='h2',hostname='host-h2',gpus=[0])],
                                       control=[dict(alias='c1',hostname='host-c1',gpus=[0,1])]),coord='/coord')
            for key in ['simulator','runtime','sim_env','cuda','config']:p.c[key]='/'+key
            p.s['jobs'].update(export_history=dict(output='/export/h'),export_control=dict(output='/export/c'))
            with patch('History.pipeline.remote',return_value=None),patch('History.pipeline.launch',side_effect=lambda *a,**k:dict(pid=123,log='/log')) as launch:
                p.start_cohort('C','C',[20,35],dict(manifest='/manifest',sha256='sha',cases='/cases'))
            calls=launch.call_args_list
            self.assertEqual([c.args[0] for c in calls],['h1','h2','c1','history-node'])
            self.assertEqual([c.args[1][c.args[1].index('--label')+1] for c in calls[:-1]],['history10k','history10k','control10k'])
            self.assertEqual(len(p.s['jobs']['C']['queues']),3)
            self.assertEqual([q['node'] for q in p.s['jobs']['C']['queues']],['h1','h2','c1'])

    def test_d_overlap_waits_for_dependency_servers_and_keeps_selected_k(self):
        with tempfile.TemporaryDirectory() as root:
            p=self.pipeline(root);p.c.update(overlap_d_with_dependency=True,d_seeds=dict(manifest='/frozen'))
            p.s.update(selection=dict(k=20));p.s['jobs']['dependency']=dict(health='/dep-health')
            health=dict(workers=dict(w=dict(state='loading')),groups=dict(g=dict(runtime_alarm=False,worker_errors=[],drain_requested=False)))
            with patch('History.pipeline.read',return_value=health),patch.object(p,'start_cohort') as start:
                p.overlap_selected_d();start.assert_not_called()
                health['workers']['w']['state']='running';p.overlap_selected_d()
                start.assert_called_once_with('D20','D',[20],p.c['d_seeds'])
                p.s['jobs']['D20']=dict(root='/already-frozen');p.overlap_selected_d()
                self.assertEqual(start.call_count,1)
            del p.s['jobs']['D20'];health['groups']['g']['runtime_alarm']=True
            with patch('History.pipeline.read',return_value=health),patch.object(p,'start_cohort') as start:
                p.overlap_selected_d();start.assert_not_called()


    def test_external_node_storage_and_environment_reach_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline=self.pipeline(directory)
            pipeline.c.update(eval_nodes=dict(history=[dict(alias='remote',hostname='remote-host',gpus=[2],
                output_base='/account-owned',env=dict(PATH='/ffmpeg/bin:/usr/bin',PYTHONDONTWRITEBYTECODE='1'))]),coord='/coord')
            for key in ['simulator','runtime','sim_env','cuda','config']:pipeline.c[key]='/'+key
            pipeline.s['jobs']['export_history']=dict(output='/export/history')
            with patch('History.pipeline.remote',return_value=None) as remote,patch('History.pipeline.launch',side_effect=lambda *args,**kwargs:dict(pid=321,log='/log')) as launch:
                pipeline.start_cohort('dependency','dependency',[35],dict(manifest='/manifest',sha256='sha',cases='/cases'),arms=('history',))
            cohort=Path(pipeline.s['jobs']['dependency']['root']).name
            queue=launch.call_args_list[0]
            self.assertEqual(queue.args[0],'remote')
            self.assertIn('/account-owned/'+cohort+'_queue_history',queue.args[1])
            self.assertEqual(queue.args[4]['PATH'],'/ffmpeg/bin:/usr/bin')
            self.assertEqual(queue.args[4]['PYTHONDONTWRITEBYTECODE'],'1')
            self.assertEqual(queue.args[4]['PYTHONPATH'],'/immutable')
            self.assertIn('/account-owned/'+cohort,remote.call_args_list[0].args[1])


if __name__=='__main__':unittest.main()
