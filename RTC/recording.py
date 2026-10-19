"""Read-only RGB/target capture. No extra simulation or light randomization."""
import hashlib
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np

CAMERAS = ('head_camera', 'left_camera', 'right_camera')
INPUT_KEYS = ('observation.images.cam_high', 'observation.images.cam_left_wrist',
              'observation.images.cam_right_wrist')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8*1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2,
                  default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        f.write('\n')


def request_from_obs(obs, instruction):
    request = {key: np.array(obs['observation'][camera]['rgb'], copy=True)
               for key, camera in zip(INPUT_KEYS, CAMERAS)}
    request.update({'observation.state': np.array(obs['joint_action']['vector'], copy=True),
                    'task': instruction})
    return request


class Recorder:
    def __init__(self, root, capture_rgb):
        self.root = Path(root)
        self.root.mkdir(exist_ok=False)
        (self.root/'inference').mkdir()
        self.capture_rgb = capture_rgb
        self.proc = None
        self.frames = 0
        self.trace = (self.root/'steps.jsonl').open('x', buffering=1)
        self.fflog = (self.root/'encoder.log').open('x')
        self.closed = False

    def capture(self, env, action):
        # get_obs/_update_render can consume randomization RNG. Only read the
        # cameras after take_action updated rendering, as in the old recorder.
        env.cameras.update_picture()
        rgb = env.cameras.get_rgb()
        panels = [np.asarray(rgb[k]['rgb'], dtype=np.uint8) for k in CAMERAS]
        if len({p.shape[:2] for p in panels}) != 1:
            raise ValueError('Camera panels have different sizes')
        frame = np.ascontiguousarray(np.concatenate(panels, axis=1))
        h, w = frame.shape[:2]
        if self.proc is None:
            args = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                    '-nostdin', '-n', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}',
                    '-r', '20', '-i', 'pipe:0', '-an', '-c:v', 'libx264', '-threads', '1',
                    '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p',
                    '-movflags', '+frag_keyframe+empty_moov', str(self.root/'three_views.mp4')]
            self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                         stderr=self.fflog)
        self.proc.stdin.write(frame.tobytes())
        self.frames += 1
        self.trace.write(json.dumps(dict(step=int(env.take_action_cnt),
            action=None if action is None else np.asarray(action).tolist(),
            drive_targets=env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState(),
            success=bool(env.eval_success)))+'\n')

    def inference(self, request, response, call, step):
        values = dict(state=request['observation.state'], actions=response['action'],
                      normalized=response['_normalized_actions'], noise=response['_noise'],
                      step=np.asarray(step))
        if self.capture_rgb:
            values.update({key: request[key] for key in INPUT_KEYS})
        p = self.root/'inference'/f'{call:04d}.npz'
        with p.open('xb') as f:
            np.savez_compressed(f, **values)
        write_json(p.with_suffix('.json'), dict(call=call, step=step, block=response['_block'],
                   noise_sha256=response['_noise_sha256'], diagnostics=response['_diagnostics'],
                   raw_rgb=self.capture_rgb))

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.proc:
            self.proc.stdin.close()
            rc = self.proc.wait(timeout=60)
            if rc:
                raise RuntimeError(f'Video encoding failed: {rc}')
        self.trace.close()
        self.fflog.close()

    def finish(self):
        self.close()
        files = [dict(path=str(p.relative_to(self.root)), bytes=p.stat().st_size, sha256=sha(p))
                 for p in sorted(self.root.rglob('*')) if p.is_file()]
        write_json(self.root/'manifest.json', dict(files=files, frames=self.frames,
            raw_inference_rgb=self.capture_rgb, camera_order=CAMERAS, video_fps=20,
            video_note='One frame per high-level action, not simulated wall-clock playback.'))
        return sha(self.root/'manifest.json')
