"""GPU check that diagnostic comparisons retain physical BF16 rounding."""
import argparse
import json
from pathlib import Path

import torch

from History.metrics import add_residual_fp32,residual_metrics


def main(args):
    torch.manual_seed(42)
    token=torch.randn(16,768,device='cuda',dtype=torch.bfloat16)*100
    residual=torch.randn(16,768,device='cuda',dtype=torch.float32)*.1
    compiled_metrics=torch.compile(residual_metrics)
    compiled_add=torch.compile(add_residual_fp32)
    reports=[]
    for count in (16,8,0):
        active=torch.arange(16,device='cuda')<count
        values=residual*active[:,None]
        eager=residual_metrics(values,token,active)
        observed=compiled_metrics(values,token,active)
        comparison={name:dict(eager=float(eager[name]),compiled=float(observed[name]),
            max_abs=float((eager[name]-observed[name]).abs())) for name in eager}
        addition=compiled_add(token,values)
        reference=add_residual_fp32(token,values)
        passed=all(row['max_abs']<=1e-6 for row in comparison.values()) and torch.equal(addition,reference)
        reports.append(dict(active_samples=count,metrics=comparison,addition_exact=torch.equal(addition,reference),passed=passed))
    report=dict(passed=all(row['passed'] for row in reports),device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,reports=reports,tolerance=1e-6,
        note='Only diagnostic cast/comparison runs eagerly; FP32 residual addition remains compiled and exactly matches eager')
    with Path(args.output).open('x') as stream:json.dump(report,stream,indent=2)
    print(json.dumps(report),flush=True)
    if not report['passed']:raise RuntimeError('Compiled residual diagnostics differ from eager')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    main(parser.parse_args())
