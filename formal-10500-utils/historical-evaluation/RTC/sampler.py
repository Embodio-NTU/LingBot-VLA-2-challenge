"""RTC in the model's t=1 (noise) -> t=0 (data) convention.

The upstream snapshot and simulator are untouched. Prefix encoding stays under
no_grad; only one action-expert step is live at a time. No parameter gradients
or second-order graphs are retained.
"""
from dataclasses import dataclass
import math
import sys

import torch


@dataclass(frozen=True)
class RTCConfig:
    beta: float = 5.0
    alpha: float = 1.0
    d: int = 0

    def __post_init__(self):
        if not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError('beta must be finite and nonnegative')
        if (not math.isfinite(self.alpha) or self.alpha < 0 or
                not isinstance(self.d, int) or isinstance(self.d, bool) or self.d < 0):
            raise ValueError('alpha and d must be nonnegative')


class NonFiniteGuidance(FloatingPointError):
    def __init__(self, record):
        self.record = record
        super().__init__(f'Nonfinite RTC step: {record}')


def overlap_weights(horizon, executed, active_mask, config):
    if not 0 <= executed <= horizon:
        raise ValueError('executed outside chunk')
    length = horizon - executed
    if config.d > length:
        raise ValueError('d exceeds overlap')
    w = torch.zeros(horizon, dtype=torch.float32, device=active_mask.device)
    if length:
        w[:config.d] = 1
        i = torch.arange(config.d, length, device=w.device, dtype=w.dtype)
        c = (length - i) / (length - config.d + 1)
        if config.alpha < 1e-7:
            soft = c.square()
        else:
            # Equivalent to c*expm1(alpha*c)/expm1(alpha), avoiding
            # overflow for arbitrary user inputs as well as alpha=0.
            soft = c * torch.exp(config.alpha * (c - 1)) * (-torch.expm1(-config.alpha*c)) / (-math.expm1(-config.alpha))
        w[config.d:length] = soft
    return w[:, None] * active_mask.to(torch.float32)[None, :]


def guidance_scale(t, beta):
    t = float(t)
    if not 0 <= t <= 1:
        raise ValueError(f'time outside [0,1]: {t}')
    if t == 0 or t == 1:
        return beta
    return min(beta, (t*t + (1-t)*(1-t)) / (t*(1-t)))


def vjp_guidance(x, v, t, target, weights):
    """J_(x-t*v)^T W(Y-(x-t*v)); W appears once, not squared."""
    f = x - t * v
    accum_dtype = torch.promote_types(f.dtype, torch.float32)
    # The cotangent is data, never a second-order graph. This also accepts
    # targets supplied by an inference_mode client without saving them in AD.
    with torch.no_grad():
        residual = weights.to(accum_dtype) * (target.to(accum_dtype) - f.to(accum_dtype))
    g, = torch.autograd.grad(f, x, grad_outputs=residual.to(f.dtype),
                             create_graph=False, retain_graph=False)
    return f.detach(), residual, g.detach()


def _audit(values, t, dt, scale, step, active_mask):
    finite = {}
    for name, value in values.items():
        a = value.detach()
        finite[name] = dict(nan=int(torch.isnan(a).sum()),
                            posinf=int(torch.isposinf(a).sum()),
                            neginf=int(torch.isneginf(a).sum()))
    def norm(a, active=True):
        z = a.detach().float()
        if active:
            z = z[..., active_mask]
        return float(torch.linalg.vector_norm(z))
    vn = norm(values['v'])
    gn = norm(values['g'])
    cn = norm(values['correction'])
    record = dict(step=step, t=float(t), dt=float(dt), lambda_=scale,
                  v_norm=vn, g_norm=gn, correction_norm=cn,
                  ratio=cn/max(vn, 1e-12), near_zero_v=vn < 1e-12,
                  v_norm_all=norm(values['v'], False),
                  correction_norm_all=norm(values['correction'], False),
                  finite=finite)
    if any(n for counts in finite.values() for n in counts.values()):
        raise NonFiniteGuidance(record)
    return record


def denoise(velocity, noise, num_steps, *, target=None, weights=None,
            beta=0., grad_kernel=False, active_mask=None, records=None):
    """Euler integration preserving the original dtype, grid and update order.

    `grad_kernel=True,beta=0` is the same-kernel control. An absent target (the
    first chunk) performs unguided inference; it never fabricates old actions.
    """
    if noise.requires_grad or num_steps <= 0 or not math.isfinite(beta) or beta < 0:
        raise ValueError('invalid denoising input')
    if (target is None) != (weights is None):
        raise ValueError('target and weights must be supplied together')
    if target is not None and (target.shape != noise.shape or weights.shape != noise.shape[-2:]):
        raise ValueError('target/weight shape mismatch')
    active_mask = (torch.ones(noise.shape[-1], dtype=torch.bool, device=noise.device)
                   if active_mask is None else active_mask.to(noise.device, torch.bool))
    guided = target is not None and beta > 0 and bool(weights.any())
    dt = torch.tensor(-1.0/num_steps, dtype=noise.dtype, device=noise.device)
    t = torch.tensor(1.0, dtype=noise.dtype, device=noise.device)
    x = noise.detach().clone()
    step = 0
    while t >= -dt/2:
        scale = guidance_scale(t, beta) if guided else 0.
        if guided or grad_kernel:
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                v = velocity(x, t.expand(x.shape[0]))
                if guided:
                    f, r, g = vjp_guidance(x, v, t, target, weights)
                else:
                    f, r, g = (x-t*v).detach(), torch.zeros_like(x), torch.zeros_like(x)
        else:
            with torch.no_grad():
                v = velocity(x, t.expand(x.shape[0]))
                f, r, g = x-t*v, torch.zeros_like(x), torch.zeros_like(x)
        with torch.no_grad():
            x = x.detach()
            v = v.detach()
            correction = (scale * g.float()).to(v.dtype)
            # Do not subtract a rounded zero in the regression path.
            adjusted = v-correction if guided else v
            before = x.clone() if records is not None else None
            x += dt * adjusted
            if records is not None:
                record = _audit(dict(x=before, v=v, f=f, r=r, g=g,
                                     correction=correction, x_next=x),
                                t, dt, scale, step, active_mask)
                records.append(record)
            elif not torch.isfinite(x).all():
                raise FloatingPointError('nonfinite denoising result')
            t += dt
        step += 1
    return x.detach()


def sample_actions(model, images, img_masks, lang_tokens, lang_masks, state,
                   *, noise, image_grid_thw=None, target=None, weights=None,
                   beta=0., grad_kernel=False, active_mask=None, records=None):
    """Drop-in isolated sampler; `model` is upstream FlowMatchingV2."""
    if getattr(model, '_use_compile_predict_velocity', False):
        raise ValueError('RTC requires the preregistered noncompiled model')
    # This also works when called from a @no_grad deployment wrapper. A true
    # outer inference_mode would create inference tensors unsafe for backward;
    # explicitly disable it before constructing the detached prefix.
    with torch.inference_mode(False), torch.no_grad():
        state = state.detach().clone()
        (prefix, pad, att, positions, visual, deepstack) = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks,
            image_grid_thw=image_grid_thw)
        mask_fn = sys.modules[type(model).__module__].make_att_2d_masks
        _, cache, _ = model.qwenvl_with_expert.forward(
            attention_mask=mask_fn(pad, att), position_ids=positions,
            vlm_position_ids=positions, past_key_values=None,
            inputs_embeds=[prefix, None], use_cache=model.config.use_cache,
            fill_kv_cache=True, visual_pos_masks=visual,
            deepstack_visual_embeds=deepstack)
        assert not prefix.requires_grad
        def velocity(x, t):
            return model.predict_velocity(state, pad, cache, x, t,
                                          prefix_position_ids=positions)
        return denoise(velocity, noise.clone(), model.config.num_steps,
                       target=target, weights=weights, beta=beta,
                       grad_kernel=grad_kernel, active_mask=active_mask,
                       records=records)


def sample_original(model, inputs, noise, active_mask, records):
    """Call the unchanged upstream sampler, observing its velocity calls only.

    The synchronous server serializes calls. No observer changes model inputs,
    outputs, RNG or the upstream integration loop; the method is restored even
    on failure. This keeps the original and combined baselines on their actual
    inference-only kernel, including its measured numerical variability.
    """
    predict = model.predict_velocity
    dt = torch.tensor(-1.0/model.config.num_steps, dtype=noise.dtype, device=noise.device)
    def observe(state, pad, cache, x, t, **kw):
        v = predict(state, pad, cache, x, t, **kw)
        zero = torch.zeros_like(x)
        record = _audit(dict(x=x, v=v, f=x-t[0]*v, r=zero, g=zero,
                             correction=zero, x_next=x+dt*v),
                        t[0], dt, 0., len(records), active_mask.to(x.device))
        records.append(record)
        return v
    model.predict_velocity = observe
    try:
        with torch.no_grad():
            return model.sample_actions(**inputs, noise=noise.clone())
    finally:
        model.predict_velocity = predict
