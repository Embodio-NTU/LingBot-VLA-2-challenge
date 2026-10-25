"""Independent random streams shared by the paired arms."""
import math

import torch


def history_learning_rate(update):
    if not 1 <= update <= 3000:
        raise ValueError('History update must be in 1..3000')
    if update <= 100:
        return 1e-3 * update / 100
    return 3e-4 + .5 * (1e-3 - 3e-4) * (1 + math.cos(math.pi * (update - 100) / 2900))


class SharedSchedule:
    def __init__(self, device, rank):
        self.streams = {name: torch.Generator(device=device).manual_seed(410042 + rank * 10000 + index * 1009)
                        for index, name in enumerate(('clean', 'history_drop', 'state_mode', 'state_noise'))}

    def sample(self, visual_gates, state, update, global_clean=None):
        if visual_gates.shape != (len(state), 5) or visual_gates.dtype != torch.bool:
            raise ValueError('Paired schedule requires the original visual gates')
        strength = min(max(update / 300, 0.), 1.)
        def uniform(name):
            return torch.rand(len(state), device=state.device, generator=self.streams[name])
        clean = ~visual_gates[:, 0] & (uniform('clean') < .2)
        if global_clean is not None:
            if global_clean.shape != clean.shape or global_clean.dtype != torch.bool or (global_clean & visual_gates[:, 0]).any():
                raise ValueError('Global clean marker disagrees with original visual bucket')
            clean = global_clean
        history_drop = ~clean & (uniform('history_drop') < .25 * strength)
        mode = uniform('state_mode')
        noise_active = ~clean & (mode < .2 * strength)
        drop_requested = ~clean & (mode >= .2 * strength) & (mode < .3 * strength)
        drop_active = drop_requested & ~history_drop
        noise = torch.randn(state.shape, device=state.device, dtype=torch.float32,
                            generator=self.streams['state_noise']) * (.02 * strength)
        noise[:, 12:] = 0
        noise *= noise_active[:, None]
        return dict(clean=clean, history_drop=history_drop, noise=noise, state_drop=drop_active,
                    strength=strength, noise_active=noise_active, drop_requested=drop_requested)

    def state_dict(self):
        return {name: stream.get_state() for name, stream in self.streams.items()}

    def load_state_dict(self, state):
        if set(state) != set(self.streams):
            raise ValueError('Paired random stream contract mismatch')
        for name, stream in self.streams.items():
            stream.set_state(state[name].cpu())
