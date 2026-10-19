"""Small headless render/physics probe in an existing simulation environment."""
import argparse
import json
from pathlib import Path

import numpy as np
import sapien.core as sapien
import torch


def main(a):
    engine = sapien.Engine()
    renderer = sapien.SapienRenderer(offscreen_only=True)
    engine.set_renderer(renderer)
    scene = engine.create_scene()
    scene.set_timestep(1 / 240)
    scene.add_ground(0)
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[.1, .1, .1])
    builder.add_box_visual(half_size=[.1, .1, .1], material=[.8, .2, .2, 1.])
    cube = builder.build(name='probe_cube')
    cube.set_pose(sapien.Pose([0, 0, .3]))
    scene.set_ambient_light([.5, .5, .5])
    scene.add_directional_light([0, 1, -1], [.7, .7, .7])
    camera = scene.add_camera('probe', 128, 128, 1, .01, 10)
    camera.set_pose(sapien.Pose([-1, 0, .3]))
    for _ in range(240):
        scene.step()
    scene.update_render()
    camera.take_picture()
    rgba = camera.get_picture('Color')
    assert rgba.shape == (128, 128, 4) and np.isfinite(rgba).all()
    assert np.std(rgba[..., :3]) > .01 and abs(cube.get_pose().p[2]-.1) < .01
    with Path(a.output).open('x') as f:
        json.dump(dict(state='PASS', torch=torch.__version__,
            gpu=torch.cuda.get_device_name(0), rgba_shape=rgba.shape,
            image_std=float(np.std(rgba[..., :3])), cube_z=float(cube.get_pose().p[2])), f, indent=2)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True)
    main(p.parse_args())
