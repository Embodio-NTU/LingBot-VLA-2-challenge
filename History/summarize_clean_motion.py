#!/usr/bin/env python3
"""Read only released clean poses; kinematic phase estimates, not contact labels."""
import argparse
from pathlib import Path
import json
import numpy as np
import h5py


def summarize(root):
    result = {}
    for task in ['click_bell', 'lift_pot', 'move_can_pot', 'click_alarmclock', 'press_stapler', 'stamp_seal']:
        episodes, delta = [], [[], []]
        for episode in range(50):
            path = Path(root)/task/'aloha-agilex_clean_50/data'/f'episode{episode}.hdf5'
            with h5py.File(path) as f:
                p = np.stack([f['endpose/left_endpose'][:, :3], f['endpose/right_endpose'][:, :3]], 1)
            dp = np.linalg.norm(np.diff(p, axis=0), axis=-1)
            for arm in range(2): delta[arm].extend(dp[:, arm])
            row = dict(episode=episode, frames=len(p), near_duplicate_fraction=float(np.mean(np.max(dp, axis=1)<1e-5)))
            if task == 'click_bell':
                # Last completed down/up excursion: late bottom near final height−45mm.
                arm = int(np.argmax(np.sum(dp, axis=0))); z = p[:, arm, 2]
                candidates = np.where((z < z[-1]-.030) & (np.arange(len(z)) > len(z)*.35))[0]
                if len(candidates):
                    bottom = int(candidates[np.argmin(z[candidates])]); top = z[-1]
                    start_candidates = np.where(z[:bottom] >= top-.002)[0]
                    finish_candidates = np.where(z[bottom:] >= top-.002)[0]
                    if len(start_candidates) and len(finish_candidates):
                        start = int(start_candidates[-1]); finish = int(bottom+finish_candidates[0])
                        # Backtrack the final descent, excluding long stationary approach/closure.
                        dz = np.diff(z)
                        moving = np.where(dz[:bottom] < -.0005)[0]
                        motion_start = bottom
                        if len(moving):
                            motion_start = int(moving[-1])
                            for index in moving[-2::-1]:
                                if motion_start-int(index) > 3: break
                                motion_start = int(index)
                        row.update(motion_down_steps=bottom-motion_start,
                                   motion_down_up_steps=finish-motion_start,
                                   motion_start=motion_start)
                        row.update(arm=arm, down_start=start, bottom=bottom, up_end=finish,
                                   down_steps=bottom-start, up_steps=finish-bottom,
                                   phase_steps=finish-start, excursion_m=float(top-z[bottom]))
            episodes.append(row)
        report = dict(episodes=episodes, delta_m={name:np.quantile(delta[i], [.5,.9,.99]).tolist() for i,name in enumerate(['left','right'])})
        phases = [r for r in episodes if 'phase_steps' in r]
        if phases:
            report['bell_phase_estimate'] = dict(n=len(phases), method='late final-height minus 30mm basin; top return within 2mm; no contact/segment labels',
                **{k:dict(median=float(np.median([r[k] for r in phases])), p90=float(np.quantile([r[k] for r in phases], .9))) for k in ['down_steps','up_steps','phase_steps','motion_down_steps','motion_down_up_steps']})
        result[task] = report
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--raw-root', required=True); p.add_argument('--output', required=True)
    a=p.parse_args()
    data=summarize(a.raw_root)
    with open(a.output, 'x') as f: json.dump(data, f, indent=2)
    for task, v in data.items(): print(task, v.get('bell_phase_estimate', v['delta_m']))
