#!/usr/bin/env python3
"""Create immutable audit tables and plots from retained Stage A replay arrays."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def quantiles(x):
    return np.quantile(x, [.5,.9,.99]).tolist() if len(x) else None


def main(root, output):
    root, output = Path(root), Path(output)
    output.mkdir(exist_ok=False)
    results, metrics = [], []
    for p in sorted(root.glob('*_seed*/result.json')):
        r = json.loads(p.read_text()); r['directory'] = p.parent.name; results.append(r)
        arrays = p.parent/'replay_arrays.npz'
        if not arrays.exists(): continue
        a = np.load(arrays); n = r['complete_prefix_frames']
        ref, online = a['recorded'][:n], a['online'][:n]
        segments = json.loads((p.parent/'segments.json').read_text())
        # A delta at index i crosses a segment boundary when i+1=segment.first.
        bounds = {s['first']-1 for s in segments[1:] if 0<s['first']<n}
        interior = np.array([i not in bounds for i in range(n-1)])
        fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout='constrained')
        with (output/(p.parent.name+'_steps.csv')).open('x', newline='') as f:
            writer=csv.writer(f); writer.writerow(['t','arm','position_error_m','rotation_error_deg','reference_z','online_z','boundary_before'])
            for arm, name in enumerate(['left','right']):
                dref = np.linalg.norm(np.diff(ref[:,arm,:3],axis=0),axis=-1)
                donline = np.linalg.norm(np.diff(online[:,arm,:3],axis=0),axis=-1)
                metrics.append(dict(task=r['task'],seed=r['seed'],arm=name,complete_actions=n-1,
                     observed_dense_boundary_fraction=len(bounds)/max(n-1,1),
                     observed_dense_frame_coverage=sum(max(0,min(n,s['stop'])-min(n,s['first'])) for s in segments)/n,
                     boundary_scope='dense-action observer only; dual-arm simultaneous path may be unobserved',
                     reference_delta_all=quantiles(dref),online_delta_all=quantiles(donline),
                     reference_delta_no_boundaries=quantiles(dref[interior]),online_delta_no_boundaries=quantiles(donline[interior]),
                     near_duplicate_reference_fraction=float(np.mean(dref<1e-5))))
                for t in range(n): writer.writerow([t,name,a['position_error'][t,arm],a['rotation_error_deg'][t,arm],ref[t,arm,2],online[t,arm,2],int(t-1 in bounds)])
                axes[arm,0].plot(a['position_error'][:,arm]*1000,label='position mm')
                axes[arm,0].plot(a['rotation_error_deg'][:,arm],label='rotation deg')
                axes[arm,0].set_title(name+' paired error');axes[arm,0].legend()
                axes[arm,1].hist(dref*1000,bins=25,alpha=.5,label='recorded')
                axes[arm,1].hist(donline*1000,bins=25,alpha=.5,label='online')
                axes[arm,1].set_title('Adjacent displacement (mm)');axes[arm,1].legend()
                axes[arm,2].plot(a['recorded'][:,arm,2],label='recorded full')
                axes[arm,2].plot(a['online'][:,arm,2],label='online (last may censor)')
                axes[arm,2].axvline(n-1,color='black',linestyle='--',label='last complete frame')
                axes[arm,2].set_title('World z (metres)');axes[arm,2].legend()
        fig.suptitle(p.parent.name)
        fig.savefig(output/(p.parent.name+'.png'),dpi=130);plt.close(fig)
    with (output/'summary.json').open('x') as f: json.dump(dict(results=results,boundary_sensitivity=metrics),f,indent=2)
    print(json.dumps([dict(directory=r['directory'],status=r['status'],alarms=r.get('alarms',[])) for r in results],indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();main(a.root,a.output)
