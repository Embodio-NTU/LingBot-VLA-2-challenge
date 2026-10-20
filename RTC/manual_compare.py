"""Build an offline paired video page from six explicitly requested episodes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess


TASKS = ('click_bell', 'click_alarmclock', 'place_can_basket')


def build(root):
    root = Path(root)
    rows = []
    groups = []
    for task in TASKS:
        methods = []
        for condition in ('rtc', 'combined'):
            directory = root/'episodes'/task/condition
            row = json.loads((directory/'result.json').read_text())
            manifest = json.loads((directory/'artifacts/manifest.json').read_text())
            video = directory/'artifacts/three_views.mp4'
            expected = next(x for x in manifest['files'] if x['path'] == 'three_views.mp4')
            if hashlib.sha256(video.read_bytes()).hexdigest() != expected['sha256']:
                raise ValueError(f'Video hash mismatch: {video}')
            if (row['task'], row['condition'], row['status']) != (task, condition, 'valid'):
                raise ValueError('Incomplete or mismatched episode')
            if manifest['frames'] != row['episode_steps']+1:
                raise ValueError('Video does not cover every high-level step')
            # Fragmented recorder files begin at PTS=0.1s. A stream-copy remux
            # gives the browser a zero origin without cutting/reencoding frames.
            playback = directory/'playback.mp4'
            if not playback.exists():
                subprocess.run(['ffmpeg', '-v', 'error', '-n', '-i', str(video),
                    '-map', '0:v:0', '-c', 'copy', '-movflags', '+faststart',
                    str(playback)], check=True)
            def packets(path):
                return json.loads(subprocess.check_output(['ffprobe', '-v', 'error',
                    '-show_packets', '-show_data_hash', 'sha256', '-show_entries',
                    'packet=data_hash', '-of', 'json', str(path)]))['packets']
            if packets(video) != packets(playback):
                raise ValueError('Remux changed encoded video packets')
            frames = manifest['frames']
            methods.append(dict(condition=condition, success=row['success'],
                frames=frames, fps=manifest['video_fps'], steps=row['episode_steps'],
                video=playback.relative_to(root).as_posix(),
                original_video=video.relative_to(root).as_posix(),
                result=(directory/'result.json').relative_to(root).as_posix(),
                calls=row['num_inference_calls'], nonfinite=row['nonfinite'],
                wall_time_s=row['wall_time_s']))
            rows.append(row)
        a, b = rows[-2:]
        for key in ('seed', 'case_sha256', 'checkpoint', 'setting', 'k', 'seed_manifest_sha256'):
            if a[key] != b[key]:
                raise ValueError(f'Paired episode differs: {key}')
        if a['nonfinite'] or b['nonfinite']:
            raise ValueError('Nonfinite run must be reported separately')
        groups.append(dict(task=task, seed=a['seed'], checkpoint=a['checkpoint'],
            setting=a['setting'], k=a['k'], beta=a['beta'], alpha=a['alpha'],
            d=a['d'], instruction=a.get('instruction', ''), methods=methods))
    (root/'comparison.json').write_text(json.dumps(groups, ensure_ascii=False, indent=2))
    template = Path(__file__).with_name('manual_compare.html').read_text()
    (root/'index.html').write_text(template.replace('__DATA__', json.dumps(groups, ensure_ascii=False).replace('<', '\\u003c')))
    fields = ('task', 'condition', 'setting', 'seed', 'checkpoint', 'k', 'beta', 'alpha',
              'd', 'status', 'success', 'episode_steps', 'num_inference_calls', 'nonfinite', 'wall_time_s')
    with (root/'results.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    return groups


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    args = parser.parse_args()
    print(json.dumps(build(args.directory), ensure_ascii=False, indent=2))
