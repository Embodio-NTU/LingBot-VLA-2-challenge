"""Serial checkpoint probe queue on a separate GPU; no training control or gates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--roots', nargs=2, required=True)
    parser.add_argument('--output', required=True)
    args=parser.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    steps=(17000,17500,18000,18500,19000)
    while True:
        outstanding=False
        for step in steps:
            for arm,root in zip(('A','B'),map(Path,args.roots)):
                destination=output/arm/f'step_{step}.json'
                if destination.exists() or destination.with_suffix('.json.failed.json').exists():
                    continue
                outstanding=True
                inputs=root/'output/diagnostic_inputs/resume_17000.pt'
                config=root/'config-current.yaml'
                checkpoint=(Path('/mnt/cyh/lingbot-v7-resume16000-18000-20261024-retry5/output/checkpoints/global_step_17000')
                    if step==17000 else root/'output/checkpoints'/f'global_step_{step}')
                if not inputs.is_file() or not (checkpoint/'model/.metadata').is_file() or not (checkpoint/'optimizer/.metadata').is_file():
                    continue
                if len(list((checkpoint/'extra_state').glob('*.pt')))!=8:
                    continue
                if step!=17000 and f'Distributed checkpoint saved at {checkpoint} successfully!' not in (root/'logs/train-current.log').read_text(errors='replace'):
                    continue
                destination.parent.mkdir(parents=True,exist_ok=True)
                with destination.with_suffix('.log').open('a') as log:
                    print(f'PROBE_START {arm} {step}',flush=True)
                    try:
                        result=subprocess.run([sys.executable,'-m','depth_priority.diagnostics',
                            '--config',str(config),'--checkpoint',str(checkpoint),'--inputs',str(inputs),
                            '--output',str(destination)],stdout=log,stderr=subprocess.STDOUT,timeout=3600)
                        if result.returncode and not destination.with_suffix('.json.failed.json').exists():
                            destination.with_suffix('.json.failed.json').write_text(json.dumps(dict(failed=True,returncode=result.returncode)))
                        print(f'PROBE_EXIT {arm} {step} {result.returncode}',flush=True)
                    except subprocess.TimeoutExpired:
                        destination.with_suffix('.json.failed.json').write_text(json.dumps(dict(failed=True,error='probe timeout')))
        if not outstanding:
            return
        time.sleep(30)


if __name__=='__main__':
    main()
