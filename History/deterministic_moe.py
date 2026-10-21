"""Inference-only fixed-order reduction for the upstream robby MoE kernel.

Keep the upstream routing, gate/up GEMMs, activation, intermediate dtype and
down GEMM tiles. Store each route's FP32 output separately, then sum slots in
ascending order instead of floating-point atomic_add. No training code or
weights change. Upstream source remains pristine.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _down(inter_ptr, down_ptr, counts_ptr, rows_ptr, slots_ptr, route_out_ptr,
          D: tl.constexpr, TOPK: tl.constexpr, I: tl.constexpr,
          MAX_ROUTES: tl.constexpr, BLOCK_M: tl.constexpr,
          BLOCK_D: tl.constexpr, BLOCK_I: tl.constexpr):
    expert = tl.program_id(0)
    bid_m = tl.program_id(1)
    bid_d = tl.program_id(2)
    count = tl.load(counts_ptr + expert).to(tl.int32)
    start_m = bid_m * BLOCK_M
    if start_m >= count:
        return
    route_idx = start_m + tl.arange(0, BLOCK_M)
    offs_d = bid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_i = tl.arange(0, BLOCK_I)
    valid_m = route_idx < count
    rows = tl.load(rows_ptr + expert * MAX_ROUTES + route_idx,
                   mask=valid_m, other=0).to(tl.int32)
    slots = tl.load(slots_ptr + expert * MAX_ROUTES + route_idx,
                    mask=valid_m, other=0).to(tl.int32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    for i0 in range(0, I, BLOCK_I):
        is_ = i0 + offs_i
        x = tl.load(inter_ptr + ((rows[:, None] * TOPK + slots[:, None]) * I + is_[None, :]),
                    mask=valid_m[:, None] & (is_[None, :] < I), other=0.0)
        w = tl.load(down_ptr + (expert * D + offs_d[None, :]) * I + is_[:, None],
                    mask=(offs_d[None, :] < D) & (is_[:, None] < I), other=0.0)
        acc += tl.dot(x, w)
    tl.store(route_out_ptr + (rows[:, None] * TOPK + slots[:, None]) * D + offs_d[None, :],
             acc, mask=valid_m[:, None] & (offs_d[None, :] < D))


@triton.jit
def _sum_slots(route_out_ptr, out_ptr, N: tl.constexpr, D: tl.constexpr,
               TOPK: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // D, offset % D
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for slot in tl.static_range(TOPK):
        total = total + tl.load(route_out_ptr + (row * TOPK + slot) * D + col,
                                mask=offset < N, other=0.0)
    tl.store(out_ptr + offset, total, mask=offset < N)


def deterministic_moe_forward(hidden_states, routing_weights, selected_experts,
                              gate_weight, up_weight, down_weight, workspace=None):
    from lingbotvla.ops.robby_moe import (
        _zero_i32_kernel, _moe_pack_selected_kernel, _moe_gate_up_grouped_kernel,
    )
    t, d = hidden_states.shape
    e, intermediate, weight_d = gate_weight.shape
    top_k = selected_experts.shape[1]
    if weight_d != d or up_weight.shape != gate_weight.shape or down_weight.shape != (e, d, intermediate):
        raise ValueError('Invalid MoE weight shapes')
    if not hidden_states.is_cuda or torch.is_grad_enabled():
        raise ValueError('Fixed-order MoE is inference-only on CUDA')
    max_routes = t * top_k
    if workspace is None:
        workspace = dict(
            counts=torch.empty(e, device=hidden_states.device, dtype=torch.int32),
            rows=torch.empty(e, max_routes, device=hidden_states.device, dtype=torch.int32),
            slots=torch.empty(e, max_routes, device=hidden_states.device, dtype=torch.int32),
            inter=torch.empty(t, top_k, intermediate, device=hidden_states.device, dtype=hidden_states.dtype),
            out=torch.empty(t, d, device=hidden_states.device, dtype=torch.float32),
        )
    if 'route_out' not in workspace:
        workspace['route_out'] = torch.empty(t, top_k, d, device=hidden_states.device, dtype=torch.float32)
    counts, rows, slots, inter, out = (workspace[k] for k in ('counts', 'rows', 'slots', 'inter', 'out'))
    selected_i32 = selected_experts.to(torch.int32).contiguous()
    route = routing_weights.contiguous()
    _zero_i32_kernel[(1,)](counts, e, BLOCK=triton.next_power_of_2(e), num_warps=1)
    _moe_pack_selected_kernel[(t,)](
        selected_i32, route, counts, rows, slots, t, top_k, max_routes,
        BLOCK_K=triton.next_power_of_2(top_k), num_warps=1)
    _moe_gate_up_grouped_kernel[(e, triton.cdiv(max_routes, 16), triton.cdiv(intermediate, 32))](
        hidden_states, gate_weight, up_weight, counts, rows, slots, route, inter,
        t, d, e, top_k, intermediate, max_routes,
        BLOCK_M=16, BLOCK_I=32, BLOCK_D=64, num_warps=4)
    _down[(e, triton.cdiv(max_routes, 16), triton.cdiv(d, 64))](
        inter, down_weight, counts, rows, slots, workspace['route_out'],
        d, top_k, intermediate, max_routes, BLOCK_M=16, BLOCK_D=64, BLOCK_I=64, num_warps=4)
    _sum_slots[(triton.cdiv(out.numel(), 1024),)](
        workspace['route_out'], out, out.numel(), d, top_k, BLOCK=1024, num_warps=4)
    return out.reshape_as(hidden_states)


def install():
    """Install for all action-expert layers; return original for diagnostics."""
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert
    original = qwen2_action_expert.robby_moe_forward
    qwen2_action_expert.robby_moe_forward = deterministic_moe_forward
    return original
