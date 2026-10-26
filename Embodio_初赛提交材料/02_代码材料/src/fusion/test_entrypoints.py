"""CPU-only tests for runtime layout, result isolation and owned-process cleanup."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = load('fusion_run', HERE/'evaluation/run.py')
prepare = load('fusion_prepare', HERE/'prepare_runtime.py')


class EntryTests(unittest.TestCase):
    def test_replay_preserves_sparse_seeds_without_outcome_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'episodes.csv'
            path.write_text('task,setting,seed,success,checkpoint\n'
                'adjust_bottle,clean,256,0,fusion_port_v3_step500\n'
                'adjust_bottle,clean,2,1,fusion_port_v3_step500\n')
            self.assertEqual(run.recorded_seeds(path,['adjust_bottle'],['clean'],2),
                             {('adjust_bottle','clean'):[2,256]})
            with self.assertRaises(ValueError):run.recorded_seeds(path,['adjust_bottle'],['clean'],10)

    def test_variant_help_and_rejection(self):
        p = subprocess.run(['bash', str(CODE/'train.sh'), '--variant', 'prism_fusion', '--help'],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('v2|v3', p.stdout)
        p = subprocess.run(['bash', str(CODE/'eval.sh'), '--variant', 'prism_fusion', '--help'],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('--checkpoint', p.stdout)
        p = subprocess.run(['bash', str(CODE/'eval.sh'), '--variant', 'unknown'], capture_output=True)
        self.assertEqual(p.returncode, 2)
        for entry in ('train.sh', 'eval.sh'):
            implicit = subprocess.run(['bash', str(CODE/entry), '--help'], capture_output=True, text=True)
            explicit = subprocess.run(['bash', str(CODE/entry), '--variant', 'prism_fusion', '--help'], capture_output=True, text=True)
            self.assertEqual(implicit.returncode, 0, implicit.stderr)
            self.assertEqual(implicit.stdout, explicit.stdout)

    def test_explicit_fallback_keeps_d16250_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); model=root/'model'; (model/'bin').mkdir(parents=True)
            python=model/'bin/python'
            python.write_text('#!'+sys.executable+'\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
            python.chmod(0o755)
            env=dict(os.environ, MODEL_ENV=str(model), ROBOTWIN_INSTALL=str(root/'sim'),
                     QWEN3VL_PATH=str(root/'tokenizer'), CUDA_HOME=str(root/'cuda'), EVAL_OUTPUT=str(root/'output'))
            for key in ('EVAL_CHECKPOINT_DIR', 'EPISODES_PER_CELL', 'CHECKPOINT_LABEL', 'EVAL_SOURCE'):
                env.pop(key, None)
            p=subprocess.run(['bash', str(CODE/'eval.sh'), '--variant', 'lingbot_d16250'],
                             env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            args=json.loads(p.stdout)
            self.assertIn(str(CODE/'src/evaluation/run_official.py'), args)
            self.assertEqual(args[args.index('--checkpoint')+1], 'depth_d_16250')
            self.assertEqual(args[args.index('--target')+1], '100')

    def test_summary_rejects_duplicate_seeds_and_wrong_model(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); group = root/'groups/clean/adjust_bottle'; group.mkdir(parents=True)
            (group/'complete.json').write_text(json.dumps(dict(valid=2, runtime_errors=0)))
            def row(seed, success, checkpoint='fusion_port_v3_step500'):
                return dict(seed=seed, success=success, checkpoint=checkpoint,
                            task='adjust_bottle', setting='clean', status='valid')
            (group/'00000.json').write_text(json.dumps(row(2,1)))
            (group/'00001.json').write_text(json.dumps(row(5,0)))
            r = run.summarize(root,['adjust_bottle'],['clean'],2)
            self.assertEqual(r['results']['clean']['adjust_bottle'], dict(attempts=2,successes=1))
            (group/'00001.json').write_text(json.dumps(row(2,0)))
            with self.assertRaises(ValueError):run.summarize(root,['adjust_bottle'],['clean'],2)
            (group/'00001.json').write_text(json.dumps(row(5,0,'depth_d_16250')))
            with self.assertRaises(ValueError):run.summarize(root,['adjust_bottle'],['clean'],2)

    def test_portable_runtime_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); code=root/'package/code'; src=code/'src/fusion'
            for name in ('PrismWAMPort','PrismWAM','reference','Augmentation'):
                (src/name).mkdir(parents=True)
                (src/name/'test.txt').write_text(name)
            (code/'assets').mkdir()
            weights=root/'weights';weights.mkdir();(weights/'frozen').write_bytes(b'weight')
            (code/'assets/prism_fusion.manifest.json').write_text(json.dumps(dict(files={
                'frozen':dict(bytes=6,sha256=prepare.digest(weights/'frozen'))})))
            prefix=root/'prefix';prefix.mkdir();(prefix/'tensor').write_bytes(b'tensor')
            (prefix/'manifest.json').write_text(json.dumps(dict(format='lingbot10500_prefix_bf16_v1',
                retained=[dict(file='tensor') for _ in range(726)])))
            with patch.object(prepare,'HERE',src),patch.object(prepare,'CODE',code), \
                    patch.object(prepare.identity, 'check_prefix'):
                receipt=prepare.prepare(root/'runtime',weights,prefix,verify=True)
                self.assertTrue(receipt['frozen_assets_sha256_checked'])
                self.assertEqual((root/'runtime/weights/frozen').read_bytes(),b'weight')
                self.assertTrue((root/'runtime/PrismWAMPort/test.txt').is_file())
                with self.assertRaises(FileExistsError):prepare.prepare(root/'runtime',weights,prefix)

    def run_mock_campaign(self, fail):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('runtime','sim/env/bin','simroot','cuda','ckpt'):(root/name).mkdir(parents=True)
            checkpoint=root/'ckpt/model.safetensors';checkpoint.write_bytes(b'fixture')
            (checkpoint.parent/'SINGLE_COMPLETE.json').write_text(json.dumps(dict(step=500,model=checkpoint.name,sha256='test')))
            model=root/'mock-model'
            model.write_text('#!'+sys.executable+'\n'+
                'import os,sys,time,json\nfrom pathlib import Path\n'+
                'a=sys.argv;out=Path(a[a.index("--output")+1]);out.mkdir()\n'+
                '(out/"pid").write_text(str(os.getpid()))\n'+
                '(out/"ready.json").write_text("{}")\n'+
                'while True:time.sleep(0.1)\n')
            model.chmod(0o755)
            simulator=root/'sim/env/bin/python'
            simulator.write_text('#!'+sys.executable+'\n'+
                'import sys,json\nfrom pathlib import Path\n'+
                'a=sys.argv;out=Path(a[a.index("--output")+1]);out.mkdir(parents=True)\n'+
                f'failure={fail!r}\n'+
                'if failure:sys.exit(7)\n'+
                'task=a[a.index("--task")+1];setting=a[a.index("--setting")+1]\n'+
                '(out/"00000.json").write_text(json.dumps(dict(task=task,setting=setting,seed=0,success=1,status="valid",checkpoint="fusion_port_v3_step500")))\n'+
                '(out/"complete.json").write_text(json.dumps(dict(valid=1,runtime_errors=0)))\n')
            simulator.chmod(0o755)
            out=root/'evaluation'
            cmd=[sys.executable,'-B',str(HERE/'evaluation/run.py'),'--runtime',str(root/'runtime'),
                 '--checkpoint',str(checkpoint),'--model-python',str(model),'--sim-runtime',str(root/'sim'),
                 '--sim-root',str(root/'simroot'),'--output',str(out),'--cuda-home',str(root/'cuda'),
                 '--target','1','--tasks','adjust_bottle','--settings','clean','--port','0','--load-timeout','8']
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode==0,not fail,result.stderr)
            pid=int((out/'server/pid').read_text())
            with self.assertRaises(ProcessLookupError):os.kill(pid,0)
            self.assertEqual((out/'summary.json').exists(),not fail)
            self.assertFalse((out/'results.json').exists())  # subset cannot become a full result
            self.assertTrue((out/'groups/clean/adjust_bottle.log').exists())

    def test_server_cleanup_on_success(self):self.run_mock_campaign(False)
    def test_server_cleanup_on_worker_failure(self):self.run_mock_campaign(True)


if __name__ == '__main__':
    unittest.main()
