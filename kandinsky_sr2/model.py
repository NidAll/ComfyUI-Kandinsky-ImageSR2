"""Native ComfyUI model implementation for Kandinsky-ImageSR-2.0.

Uses ComfyUI operations, comfy-kitchen fused AdaLN and in-place QK-RMSNorm+RoPE,
fused linear+residual epilogues via ``comfy.ops.linear_input_act``, optional
Triton fused residual/bias+AdaLN epilogues (with eager fallback), ComfyUI
dynamic-VBAR block prefetching, and opaque ComfyUI attention dispatch
(``ComfyAttention`` / ``optimized_attention``).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.modules.attention import (
    AttentionTensorContainer,
    ComfyAttention,
    optimized_attention,
)

try:
    import comfy.model_prefetch as _model_prefetch
except ImportError:
    _model_prefetch = None

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

# 19-row tables shipped by the first upstream release (x2/x4 only).
LEGACY_BAKED_TIMESTEPS: tuple[float, ...] = (
    0.07,
    0.086,
    0.1,
    0.118,
    0.134,
    0.15,
    0.17,
    0.18,
    0.1885,
    0.207,
    0.21,
    0.2255,
    0.244,
    0.27,
    0.278,
    0.3,
    0.312,
    0.346,
    0.38,
)

# Low-noise rows added upstream for native-resolution (x1) enhancement; they precede the legacy rows.
X1_ONLY_TIMESTEPS: tuple[float, ...] = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05)

# 26-row tables of the current upstream release (x1/x2/x4).
DEFAULT_BAKED_TIMESTEPS: tuple[float, ...] = X1_ONLY_TIMESTEPS + LEGACY_BAKED_TIMESTEPS

UPSCALE_FACTORS: tuple[int, ...] = (1, 2, 4)

CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}

DEFAULT_TIMESTEPS: dict[int, float] = {factor: values[4] for factor, values in CREATIVITY_TIMESTEPS.items()}


def baked_timesteps_for_rows(num_rows: int) -> tuple[float, ...]:
    """Infer the baked timestep list from table row count when checkpoint metadata lacks it."""
    for candidate in (DEFAULT_BAKED_TIMESTEPS, LEGACY_BAKED_TIMESTEPS):
        if len(candidate) == num_rows:
            return candidate
    raise ValueError(
        f"Cannot infer baked_timesteps for {num_rows} table rows without checkpoint metadata "
        f"(known layouts: {len(DEFAULT_BAKED_TIMESTEPS)} or {len(LEGACY_BAKED_TIMESTEPS)} rows)"
    )


VAE_SCALING_FACTOR: float = 0.3611
LAYERNORM_EPS: float = 1e-5
RMSNORM_EPS: float = float(torch.finfo(torch.float32).eps)

# Flash (pruned 47-block 2B): the bridge projection runs before this block, attention is a
# 2D neighborhood of this many patches, and queries are gathered in square blocks of this side.
FLASH_BRIDGE_INDEX: int = 35
FLASH_NEIGHBORHOOD_WINDOW: int = 31
_NEIGHBORHOOD_QUERY_BLOCK: int = 16

# Feed-forward runs in token chunks past this length so whole-image Flash latents stay bounded.
FF_TOKEN_CHUNK: int = 32768


def _get_ck():
    if not getattr(comfy.quant_ops, "_CK_AVAILABLE", False):
        return None
    return getattr(comfy.quant_ops, "ck", None)


def _has_ck_adaln(x: torch.Tensor) -> bool:
    ck = _get_ck()
    return (
        ck is not None
        and hasattr(ck, "adaln")
        and x.is_cuda
        and not comfy.model_management.in_training
    )


def _has_ck_rms_rope_(q: torch.Tensor, k: torch.Tensor) -> bool:
    ck = _get_ck()
    return (
        ck is not None
        and hasattr(ck, "rms_rope_")
        and q.is_cuda
        and not comfy.model_management.in_training
        and not torch.is_grad_enabled()
        and not q.requires_grad
        and not k.requires_grad
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] >= 32
        and q.shape[-1] % 32 == 0
    )


def _linear_supports_fused_residual(linear: nn.Module, x: torch.Tensor) -> bool:
    """True when ``comfy.ops.linear_input_act`` genuinely fuses the residual epilogue."""
    if not hasattr(comfy.ops, "linear_input_act") or comfy.model_management.in_training:
        return False
    if getattr(linear, "comfy_force_forward", False) or getattr(linear, "_full_precision_mm", False):
        return False
    weight = getattr(linear, "weight", None)
    if isinstance(weight, comfy.quant_ops.QuantizedTensor):
        return True
    fp16_wanted = getattr(comfy.ops, "_fp16_linear_wanted", None)
    if callable(fp16_wanted) and fp16_wanted(x):
        return True
    return False


if _TRITON_AVAILABLE:

    @triton.jit
    def _fused_add_bias_adaln_kernel(
        x_ptr,
        bias_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        stride_x: tl.constexpr,
        stride_y: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols

        x_row_ptr = x_ptr + row * stride_x + cols
        y_row_ptr = y_ptr + row * stride_y + cols

        x_val = tl.load(x_row_ptr, mask=mask, other=0.0)
        bias_val = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        # Match reference `(x.float() + bias).to(x.dtype)` rounding before LayerNorm.
        updated_typed = (x_val.to(tl.float32) + bias_val).to(x_val.dtype)
        tl.store(x_row_ptr, updated_typed, mask=mask)

        xf = updated_typed.to(tl.float32)
        mean = tl.sum(xf, axis=0) / n_cols
        centered = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / n_cols
        rstd = tl.math.rsqrt(var + eps)

        scale_val = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        shift_val = tl.load(shift_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = centered * rstd * (scale_val + 1.0) + shift_val
        tl.store(y_row_ptr, normed.to(x_val.dtype), mask=mask)

    @triton.jit
    def _fused_gated_residual_bias_adaln_kernel(
        res_ptr,
        out_ptr,
        gate_ptr,
        bias_ptr,
        scale_ptr,
        shift_ptr,
        y_ptr,
        stride_r: tl.constexpr,
        stride_o: tl.constexpr,
        stride_y: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < n_cols

        r_row_ptr = res_ptr + row * stride_r + cols
        o_row_ptr = out_ptr + row * stride_o + cols
        y_row_ptr = y_ptr + row * stride_y + cols

        res_val = tl.load(r_row_ptr, mask=mask, other=0.0)
        out_val = tl.load(o_row_ptr, mask=mask, other=0.0)
        gate_val = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        # Match reference `(res.float() + gate * out.float()).type_as(res)` rounding.
        step1 = (res_val.to(tl.float32) + gate_val * out_val.to(tl.float32)).to(res_val.dtype)
        if HAS_BIAS:
            bias_val = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            updated_typed = (step1.to(tl.float32) + bias_val).to(res_val.dtype)
        else:
            updated_typed = step1
        tl.store(r_row_ptr, updated_typed, mask=mask)

        xf = updated_typed.to(tl.float32)
        mean = tl.sum(xf, axis=0) / n_cols
        centered = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(centered * centered, axis=0) / n_cols
        rstd = tl.math.rsqrt(var + eps)

        scale_val = tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        shift_val = tl.load(shift_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        normed = centered * rstd * (scale_val + 1.0) + shift_val
        tl.store(y_row_ptr, normed.to(res_val.dtype), mask=mask)


    @triton.jit
    def _neighborhood_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        stride_qb,
        stride_qn,
        stride_qh,
        stride_kb,
        stride_kn,
        stride_kh,
        stride_vb,
        stride_vn,
        stride_vh,
        stride_ob,
        stride_on,
        stride_oh,
        num_heads,
        height,
        width,
        window,
        tiles_w,
        qk_scale,
        TQH: tl.constexpr,
        TQW: tl.constexpr,
        KR: tl.constexpr,
        KC: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        # One program = a TQH x TQW query patch of one (batch, head). Keys stream in KR x KC
        # patches over the union of the patch's windows; the shifted-edge window test is the mask.
        tile = tl.program_id(0)
        bh = tl.program_id(1)
        b = bh // num_heads
        h = bh % num_heads
        r0 = (tile // tiles_w) * TQH
        c0 = (tile % tiles_w) * TQW
        half = window // 2

        offs_m = tl.arange(0, TQH * TQW)
        qr = r0 + offs_m // TQW
        qc = c0 + offs_m % TQW
        q_valid = (qr < height) & (qc < width)
        win_r = tl.minimum(tl.maximum(qr - half, 0), height - window)
        win_c = tl.minimum(tl.maximum(qc - half, 0), width - window)

        kr_lo = tl.minimum(tl.maximum(r0 - half, 0), height - window)
        kr_hi = tl.minimum(tl.maximum(tl.minimum(r0 + TQH, height) - 1 - half, 0), height - window) + window
        kc_lo = tl.minimum(tl.maximum(c0 - half, 0), width - window)
        kc_hi = tl.minimum(tl.maximum(tl.minimum(c0 + TQW, width) - 1 - half, 0), width - window) + window

        offs_d = tl.arange(0, HEAD_DIM)
        q_tok = qr * width + qc
        q = tl.load(
            q_ptr + b * stride_qb + h * stride_qh + q_tok[:, None] * stride_qn + offs_d[None, :],
            mask=q_valid[:, None],
            other=0.0,
        )

        m_i = tl.full([TQH * TQW], float("-inf"), tl.float32)
        l_i = tl.zeros([TQH * TQW], tl.float32)
        acc = tl.zeros([TQH * TQW, HEAD_DIM], tl.float32)

        offs_n = tl.arange(0, KR * KC)
        dr = offs_n // KC
        dc = offs_n % KC
        for kr0 in range(kr_lo, kr_hi, KR):
            for kc0 in range(kc_lo, kc_hi, KC):
                kr = kr0 + dr
                kc = kc0 + dc
                k_valid = (kr < kr_hi) & (kc < kc_hi)
                k_tok = kr * width + kc
                k = tl.load(
                    k_ptr + b * stride_kb + h * stride_kh + k_tok[:, None] * stride_kn + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
                s = tl.dot(q, tl.trans(k)) * qk_scale
                allowed = (
                    k_valid[None, :]
                    & (kr[None, :] >= win_r[:, None])
                    & (kr[None, :] < win_r[:, None] + window)
                    & (kc[None, :] >= win_c[:, None])
                    & (kc[None, :] < win_c[:, None] + window)
                )
                s = tl.where(allowed, s, float("-inf"))
                m_new = tl.maximum(m_i, tl.max(s, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                p = tl.exp2(s - m_safe[:, None])
                alpha = tl.exp2(m_i - m_safe)
                l_i = l_i * alpha + tl.sum(p, 1)
                v = tl.load(
                    v_ptr + b * stride_vb + h * stride_vh + k_tok[:, None] * stride_vn + offs_d[None, :],
                    mask=k_valid[:, None],
                    other=0.0,
                )
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m_i = m_new

        acc = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
        tl.store(
            o_ptr + b * stride_ob + h * stride_oh + q_tok[:, None] * stride_on + offs_d[None, :],
            acc.to(o_ptr.dtype.element_ty),
            mask=q_valid[:, None],
        )


_TRITON_RUNTIME_OK = _TRITON_AVAILABLE


def _can_use_triton_adaln(x: torch.Tensor) -> bool:
    return (
        _TRITON_RUNTIME_OK
        and x.is_cuda
        and not comfy.model_management.in_training
        and not torch.is_grad_enabled()
        and not x.requires_grad
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.is_contiguous()
        and x.shape[-1] <= 8192
    )


def _add_bias_and_adaln(
    x: torch.Tensor,
    bias_1d: torch.Tensor,
    scale_1d: torch.Tensor,
    shift_1d: torch.Tensor,
    *,
    exact_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``x_new = (x + bias)`` and ``y = adaln(x_new, scale, shift, 1e-5)`` in one pass."""
    global _TRITON_RUNTIME_OK
    if not exact_mode and _can_use_triton_adaln(x):
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        block_n = triton.next_power_of_2(n_cols)
        y = torch.empty_like(x)
        try:
            _fused_add_bias_adaln_kernel[(n_rows,)](
                x,
                bias_1d.contiguous(),
                scale_1d.contiguous(),
                shift_1d.contiguous(),
                y,
                n_cols,
                n_cols,
                n_cols,
                LAYERNORM_EPS,
                BLOCK_N=block_n,
            )
            return x, y
        except (OSError, RuntimeError):
            _TRITON_RUNTIME_OK = False

    x_new = (x.float() + bias_1d.view(1, 1, -1)).to(dtype=x.dtype)
    y = _apply_adaln(x_new, scale_1d.view(1, 1, -1), shift_1d.view(1, 1, -1), exact_mode=exact_mode)
    return x_new, y


def _gated_residual_bias_and_adaln(
    residual: torch.Tensor,
    out: torch.Tensor,
    gate_1d: torch.Tensor,
    bias_1d: torch.Tensor | None,
    scale_1d: torch.Tensor,
    shift_1d: torch.Tensor,
    *,
    exact_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``res_new = res + gate * out (+ bias)`` and ``y = adaln(res_new, scale, shift)``."""
    global _TRITON_RUNTIME_OK
    if not exact_mode and _can_use_triton_adaln(residual) and out.is_contiguous() and out.shape == residual.shape:
        n_cols = residual.shape[-1]
        n_rows = residual.numel() // n_cols
        block_n = triton.next_power_of_2(n_cols)
        y = torch.empty_like(residual)
        has_bias = bias_1d is not None
        bias_arg = bias_1d.contiguous() if has_bias else gate_1d.contiguous()
        try:
            _fused_gated_residual_bias_adaln_kernel[(n_rows,)](
                residual,
                out,
                gate_1d.contiguous(),
                bias_arg,
                scale_1d.contiguous(),
                shift_1d.contiguous(),
                y,
                n_cols,
                n_cols,
                n_cols,
                n_cols,
                LAYERNORM_EPS,
                HAS_BIAS=has_bias,
                BLOCK_N=block_n,
            )
            return residual, y
        except (OSError, RuntimeError):
            _TRITON_RUNTIME_OK = False

    x_new = (residual.float() + gate_1d.view(1, 1, -1).float() * out.float()).to(dtype=residual.dtype)
    if bias_1d is not None:
        x_new = (x_new.float() + bias_1d.view(1, 1, -1)).to(dtype=residual.dtype)
    y = _apply_adaln(x_new, scale_1d.view(1, 1, -1), shift_1d.view(1, 1, -1), exact_mode=exact_mode)
    return x_new, y


def _get_freqs_cpu(dim: int, max_period: float = 10000.0) -> torch.Tensor:
    """Compute 1D RoPE frequencies on CPU to match Diffusers Kandinsky5RoPE3D bit-for-bit."""
    return torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=dim, device="cpu", dtype=torch.float32)
        / dim
    )


def build_rope_3d(
    duration: int,
    height: int,
    width: int,
    axes_dims: Sequence[int] = (32, 48, 48),
    scale_factor: Sequence[float] = (1.0, 1.0, 1.0),
    max_period: float = 10000.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build interleaved 3D RoPE matrix matching Diffusers Kandinsky5RoPE3D.

    Frequencies and trig tables are constructed on CPU in FP32 so CUDA and CPU
    never diverge by 1 ULP in ``exp``/``cos``/``sin``, then transferred once to
    ``device``. Returns shape ``[1, duration * height * width, 1, head_dim // 2, 2, 2]``
    in FP32, directly compatible with ``comfy.quant_ops.ck.rms_rope_``.
    """
    pos_t = torch.arange(duration, device="cpu", dtype=torch.float32) / float(scale_factor[0])
    pos_h = torch.arange(height, device="cpu", dtype=torch.float32) / float(scale_factor[1])
    pos_w = torch.arange(width, device="cpu", dtype=torch.float32) / float(scale_factor[2])

    args_t = torch.outer(pos_t, _get_freqs_cpu(int(axes_dims[0]) // 2, max_period))
    args_h = torch.outer(pos_h, _get_freqs_cpu(int(axes_dims[1]) // 2, max_period))
    args_w = torch.outer(pos_w, _get_freqs_cpu(int(axes_dims[2]) // 2, max_period))

    args = torch.cat(
        (
            args_t.view(1, duration, 1, 1, -1).expand(1, duration, height, width, -1),
            args_h.view(1, 1, height, 1, -1).expand(1, duration, height, width, -1),
            args_w.view(1, 1, 1, width, -1).expand(1, duration, height, width, -1),
        ),
        dim=-1,
    )
    cosine = torch.cos(args)
    sine = torch.sin(args)
    rope = torch.stack((cosine, -sine, sine, cosine), dim=-1)
    rope = rope.view(1, duration * height * width, 1, -1, 2, 2).contiguous()
    if device is not None and torch.device(device).type != "cpu":
        rope = rope.to(device=device)
    return rope


def _apply_adaln(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *,
    exact_mode: bool = False,
) -> torch.Tensor:
    """Adaptive LayerNorm with eps=1e-5 matching PyTorch nn.LayerNorm."""
    if not exact_mode and _has_ck_adaln(x):
        scale_t = scale.to(device=x.device, dtype=x.dtype)
        shift_t = shift.to(device=x.device, dtype=x.dtype)
        return comfy.quant_ops.ck.adaln(x, scale_t, shift_t, LAYERNORM_EPS)
    x_f = F.layer_norm(x.float(), (x.shape[-1],), eps=LAYERNORM_EPS)
    return torch.addcmul(shift.float(), x_f, scale.float() + 1.0).to(dtype=x.dtype)


def _apply_rope_eager(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    x_ = x.float().reshape(*x.shape[:-1], -1, 1, 2)
    out = (freqs_cis * x_).sum(dim=-1)
    return out.reshape_as(x).to(dtype=x.dtype)


def _apply_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    query_norm: nn.Module,
    key_norm: nn.Module,
    *,
    exact_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm + interleaved 3D RoPE on token-major [B, N, H, D] tensors."""
    if not exact_mode and _has_ck_rms_rope_(q, k):
        with query_norm.cast_weight(q) as (q_scale, _), key_norm.cast_weight(k) as (k_scale, _):
            comfy.quant_ops.ck.rms_rope_(q, k, freqs_cis, q_scale, k_scale, RMSNORM_EPS)
        return q, k

    with query_norm.cast_weight(q) as (q_scale, _), key_norm.cast_weight(k) as (k_scale, _):
        # Match Diffusers Kandinsky5AttnProcessor: round normalized Q/K to input dtype before RoPE.
        q_normed = F.rms_norm(q.float(), (q.shape[-1],), q_scale.float(), RMSNORM_EPS).to(dtype=q.dtype)
        k_normed = F.rms_norm(k.float(), (k.shape[-1],), k_scale.float(), RMSNORM_EPS).to(dtype=k.dtype)
    q_out = _apply_rope_eager(q_normed, freqs_cis)
    k_out = _apply_rope_eager(k_normed, freqs_cis)
    return q_out, k_out


def _select_table_row(table: torch.Tensor, idx_scalar: int, device: torch.device) -> torch.Tensor:
    """Slice one row before H2D transfer so offloaded tables only copy 1/19th over PCIe."""
    if table.device == device:
        return table[idx_scalar]
    return table[idx_scalar].to(device=device, non_blocking=device.type == "cuda")


def neighborhood_window_size(height: int, width: int, window: int = FLASH_NEIGHBORHOOD_WINDOW) -> int:
    """Largest odd window not above ``window`` that fits the patch grid (upstream Flash rule)."""
    size = min(window, height, width)
    return size - (1 - size % 2)


def _neighborhood_axis(
    length: int, window: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Query blocks, covering key regions and membership masks along one grid axis.

    Each query ``i`` attends keys ``[a, a + window)`` with ``a = clamp(i - window // 2, 0, length - window)``
    (NATTEN shifted-edge neighborhoods). Returns ``(query_idx [R, qb], key_idx [R, kr], mask [R, qb, kr])``.
    """
    block = min(_NEIGHBORHOOD_QUERY_BLOCK, length)
    region = min(length, block + window - 1)
    starts = list(range(0, length - block, block)) + [length - block]
    query_idx, key_idx, masks = [], [], []
    for start in starts:
        queries = torch.arange(start, start + block)
        window_start = (queries - window // 2).clamp(0, length - window)
        key_start = min(max(start - window // 2, 0), length - region)
        keys = torch.arange(key_start, key_start + region)
        delta = keys[None, :] - window_start[:, None]
        query_idx.append(queries)
        key_idx.append(keys)
        masks.append((delta >= 0) & (delta < window))
    return (
        torch.stack(query_idx).to(device),
        torch.stack(key_idx).to(device),
        torch.stack(masks).to(device),
    )


def neighborhood_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grid_hw: tuple[int, int],
    window: int,
    *,
    preferred_attention: ComfyAttention | None = None,
    transformer_options: dict | None = None,
    exact_mode: bool = False,
) -> torch.Tensor:
    """Exact 2D neighborhood attention on token-major ``[B, H*W, heads, D]`` Q/K/V.

    Uses the fused Triton kernel when it applies. Otherwise (``exact_mode``, CPU, no Triton, or a
    backend chosen for this model) gathers ``16 x 16`` query blocks with the key region covering
    all their windows, and dispatches each block row through opaque ``optimized_attention`` with
    an additive mask. Returns ``[B, H*W, heads * D]``.
    """
    global _TRITON_RUNTIME_OK
    bsz, seq_len, heads, head_dim = q.shape
    height, width = grid_hw
    if seq_len != height * width:
        raise ValueError(f"neighborhood attention grid {grid_hw} does not match {seq_len} tokens")
    if not exact_mode and _can_use_triton_neighborhood(q, k, v, transformer_options, preferred_attention):
        try:
            return _triton_neighborhood_attention(q, k, v, grid_hw, window)
        except (OSError, RuntimeError):
            _TRITON_RUNTIME_OK = False
    window = neighborhood_window_size(height, width, window)
    q, k, v = (t.view(bsz, height, width, heads, head_dim) for t in (q, k, v))
    rows_q, rows_k, rows_m = _neighborhood_axis(height, window, q.device)
    cols_q, cols_k, cols_m = _neighborhood_axis(width, window, q.device)
    n_col = cols_q.shape[0]
    qb_h, kr_h = rows_q.shape[1], rows_k.shape[1]
    qb_w, kr_w = cols_q.shape[1], cols_k.shape[1]
    cq = cols_q.reshape(1, -1)
    ck = cols_k.reshape(1, -1)
    out = q.new_empty(bsz, height, width, heads * head_dim)
    opts = transformer_options or {}

    def blocks(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        # [B, rows, C * cols, heads, D] -> [B * C, heads, rows * cols, D]
        t = t.view(bsz, rows, n_col, cols, heads, head_dim).permute(0, 2, 4, 1, 3, 5)
        return t.reshape(bsz * n_col, heads, rows * cols, head_dim)

    for r in range(rows_q.shape[0]):
        rq = rows_q[r].view(-1, 1)
        rk = rows_k[r].view(-1, 1)
        allowed = rows_m[r][None, :, None, :, None] & cols_m[:, None, :, None, :]
        bias = torch.zeros(allowed.shape, device=q.device, dtype=q.dtype)
        bias.masked_fill_(~allowed, float("-inf"))
        bias = bias.view(1, n_col, 1, qb_h * qb_w, kr_h * kr_w).expand(bsz, -1, -1, -1, -1)
        y = optimized_attention(
            AttentionTensorContainer(blocks(q[:, rq, cq], qb_h, qb_w)),
            AttentionTensorContainer(blocks(k[:, rk, ck], kr_h, kr_w)),
            AttentionTensorContainer(blocks(v[:, rk, ck], kr_h, kr_w)),
            heads=heads,
            mask=bias.reshape(bsz * n_col, 1, qb_h * qb_w, kr_h * kr_w),
            preferred_attention=preferred_attention,
            skip_reshape=True,
            transformer_options=opts,
        )
        y = y.view(bsz, n_col, qb_h, qb_w, heads * head_dim).permute(0, 2, 1, 3, 4)
        out[:, rq, cq] = y.reshape(bsz, qb_h, n_col * qb_w, heads * head_dim)
    return out.view(bsz, seq_len, heads * head_dim)


# Query patch, key patch and launch shape of the fused neighborhood kernel (tuned on SM86 at 128 dims).
_NA_TRITON_CONFIG = dict(TQH=8, TQW=16, KR=4, KC=16, num_warps=8, num_stages=2)


def _can_use_triton_neighborhood(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    transformer_options: dict | None,
    preferred_attention: ComfyAttention | None,
) -> bool:
    """Fused kernel unless Triton is off, the tensors don't fit it, or a backend was chosen for this model."""
    opts = transformer_options or {}
    return (
        _TRITON_RUNTIME_OK
        and q.is_cuda
        and not comfy.model_management.in_training
        and not torch.is_grad_enabled()
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.shape[-1] in (64, 128)
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and v.stride(-1) == 1
        and "optimized_attention_override" not in opts
        and getattr(preferred_attention, "function", None) is None
    )


def _triton_neighborhood_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grid_hw: tuple[int, int], window: int
) -> torch.Tensor:
    """Fused 2D neighborhood attention: no gathered key regions and no mask tensors."""
    bsz, seq_len, heads, head_dim = q.shape
    height, width = grid_hw
    window = neighborhood_window_size(height, width, window)
    cfg = _NA_TRITON_CONFIG
    out = torch.empty((bsz, seq_len, heads, head_dim), device=q.device, dtype=q.dtype)
    tiles_w = triton.cdiv(width, cfg["TQW"])
    _neighborhood_attn_fwd_kernel[(triton.cdiv(height, cfg["TQH"]) * tiles_w, bsz * heads)](
        q,
        k,
        v,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        heads,
        height,
        width,
        window,
        tiles_w,
        math.log2(math.e) / math.sqrt(head_dim),
        TQH=cfg["TQH"],
        TQW=cfg["TQW"],
        KR=cfg["KR"],
        KC=cfg["KC"],
        HEAD_DIM=head_dim,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out.view(bsz, seq_len, heads * head_dim)


class VisualEmbeddings(nn.Module):
    def __init__(
        self,
        visual_dim: int,
        model_dim: int,
        patch_size: tuple[int, int, int],
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = operations.Linear(
            math.prod(patch_size) * visual_dim,
            model_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: [B, C, T, H, W] -> [B, T', H', W', model_dim]
        x = x.movedim(1, -1)
        bsz, dur, height, width, dim = x.shape
        pt, ph, pw = self.patch_size
        x = (
            x.view(bsz, dur // pt, pt, height // ph, ph, width // pw, pw, dim)
            .permute(0, 1, 3, 5, 2, 4, 6, 7)
            .flatten(4, 7)
        )
        return self.in_layer(x)


class KandinskyImageSR2Attention(nn.Module):
    def __init__(
        self,
        num_channels: int,
        head_dim: int,
        fused_qkv: bool = True,
        num_heads: int | None = None,
        neighborhood_window: int | None = None,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.comfy_attention = ComfyAttention()
        # Flash prunes heads per block, so the attention width can differ from the model width.
        self.num_heads = int(num_heads) if num_heads is not None else num_channels // head_dim
        self.head_dim = head_dim
        self.fused_qkv = fused_qkv
        self.neighborhood_window = neighborhood_window
        inner = self.num_heads * head_dim

        if fused_qkv:
            self.to_qkv = operations.Linear(
                num_channels, inner * 3, bias=True, device=device, dtype=dtype
            )
        else:
            self.to_query = operations.Linear(
                num_channels, inner, bias=True, device=device, dtype=dtype
            )
            self.to_key = operations.Linear(
                num_channels, inner, bias=True, device=device, dtype=dtype
            )
            self.to_value = operations.Linear(
                num_channels, inner, bias=True, device=device, dtype=dtype
            )

        self.query_norm = operations.RMSNorm(head_dim, eps=RMSNORM_EPS, device=device, dtype=dtype)
        self.key_norm = operations.RMSNorm(head_dim, eps=RMSNORM_EPS, device=device, dtype=dtype)
        self.out_layer = operations.Linear(
            inner, num_channels, bias=True, device=device, dtype=dtype
        )

    def compute_attention_out(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        *,
        exact_mode: bool = False,
        transformer_options: dict | None = None,
        grid_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        if self.fused_qkv:
            qkv = self.to_qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0]
            k = qkv[:, :, 1]
            v = qkv[:, :, 2]
        else:
            q = self.to_query(x).view(bsz, seq_len, self.num_heads, self.head_dim)
            k = self.to_key(x).view(bsz, seq_len, self.num_heads, self.head_dim)
            v = self.to_value(x).view(bsz, seq_len, self.num_heads, self.head_dim)

        q, k = _apply_qk_norm_rope(
            q, k, freqs_cis, self.query_norm, self.key_norm, exact_mode=exact_mode
        )

        if self.neighborhood_window is not None:
            if grid_hw is None:
                raise ValueError("neighborhood attention needs the patch grid size (grid_hw)")
            return neighborhood_attention(
                q,
                k,
                v,
                grid_hw,
                self.neighborhood_window,
                preferred_attention=self.comfy_attention,
                transformer_options=transformer_options,
                exact_mode=exact_mode,
            )

        q_c = AttentionTensorContainer(q.transpose(1, 2))
        k_c = AttentionTensorContainer(k.transpose(1, 2))
        v_c = AttentionTensorContainer(v.transpose(1, 2))
        return optimized_attention(
            q_c,
            k_c,
            v_c,
            heads=self.num_heads,
            preferred_attention=self.comfy_attention,
            skip_reshape=True,
            transformer_options=transformer_options or {},
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: torch.Tensor,
        *,
        exact_mode: bool = False,
        transformer_options: dict | None = None,
        grid_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        attn_out = self.compute_attention_out(
            x, freqs_cis, exact_mode=exact_mode, transformer_options=transformer_options, grid_hw=grid_hw
        )
        if not exact_mode and residual_scale.ndim == 1 and _linear_supports_fused_residual(self.out_layer, attn_out):
            return comfy.ops.linear_input_act(
                self.out_layer,
                attn_out,
                None,
                residual=residual,
                residual_scale=residual_scale,
            )
        out = self.out_layer(attn_out)
        if exact_mode:
            scale_f = residual_scale.view(1, 1, -1).float() if residual_scale.ndim == 1 else residual_scale.float()
            return (residual.float() + scale_f * out.float()).to(dtype=residual.dtype)
        return torch.addcmul(residual, out, residual_scale)


class KandinskyImageSR2FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        ff_dim: int,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.in_layer = operations.Linear(dim, ff_dim, bias=False, device=device, dtype=dtype)
        self.out_layer = operations.Linear(ff_dim, dim, bias=False, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: torch.Tensor,
        *,
        fast_gelu: bool = False,
        exact_mode: bool = False,
    ) -> torch.Tensor:
        hidden = self.in_layer(x)
        if not exact_mode and residual_scale.ndim == 1 and _linear_supports_fused_residual(self.out_layer, hidden):
            if fast_gelu:
                return comfy.ops.linear_input_act(
                    self.out_layer,
                    hidden,
                    "gelu_tanh",
                    residual=residual,
                    residual_scale=residual_scale,
                )
            hidden = F.gelu(hidden)
            return comfy.ops.linear_input_act(
                self.out_layer,
                hidden,
                None,
                residual=residual,
                residual_scale=residual_scale,
            )
        hidden = F.gelu(hidden, approximate="tanh" if (fast_gelu and not exact_mode) else "none")
        out = self.out_layer(hidden)
        if exact_mode:
            scale_f = residual_scale.view(1, 1, -1).float() if residual_scale.ndim == 1 else residual_scale.float()
            return (residual.float() + scale_f * out.float()).to(dtype=residual.dtype)
        return torch.addcmul(residual, out, residual_scale)


class KandinskyImageSR2Block(nn.Module):
    """Pre-baked Kandinsky-ImageSR-2.0 visual block with folded FP32 modulation table."""

    def __init__(
        self,
        model_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        fused_qkv: bool = True,
        num_heads: int | None = None,
        neighborhood_window: int | None = None,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.self_attention = KandinskyImageSR2Attention(
            model_dim,
            head_dim,
            fused_qkv=fused_qkv,
            num_heads=num_heads,
            neighborhood_window=neighborhood_window,
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.feed_forward = KandinskyImageSR2FeedForward(
            model_dim, ff_dim, device=device, dtype=dtype, operations=operations
        )
        # Precomputed visual_modulation(time_embed_table) in FP32: [T, 6, model_dim]
        # Order along dim 1: (sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate)
        self.register_buffer(
            "modulation_table",
            torch.empty(num_timesteps, 6, model_dim, device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "xattn_bias_table",
            torch.empty(num_timesteps, model_dim, device=device, dtype=torch.float32),
        )

    def _feed_forward(
        self,
        ff_in: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: torch.Tensor,
        *,
        fast_gelu: bool,
        exact_mode: bool,
    ) -> torch.Tensor:
        """Feed-forward with gated residual, in token chunks once a whole-image sequence gets long."""
        seq_len = ff_in.shape[1]
        if seq_len <= FF_TOKEN_CHUNK:
            return self.feed_forward(
                ff_in, residual=residual, residual_scale=residual_scale, fast_gelu=fast_gelu, exact_mode=exact_mode
            )
        per_token_scale = residual_scale.ndim == 3 and residual_scale.shape[1] == seq_len
        for start in range(0, seq_len, FF_TOKEN_CHUNK):
            end = min(start + FF_TOKEN_CHUNK, seq_len)
            scale = residual_scale[:, start:end] if per_token_scale else residual_scale
            residual[:, start:end] = self.feed_forward(
                ff_in[:, start:end],
                residual=residual[:, start:end],
                residual_scale=scale,
                fast_gelu=fast_gelu,
                exact_mode=exact_mode,
            )
        return residual

    def forward(
        self,
        visual_embed: torch.Tensor,
        freqs_cis: torch.Tensor,
        timestep_indices: torch.Tensor,
        *,
        uniform_timestep: bool = False,
        uniform_idx: int = 0,
        fast_gelu: bool = False,
        exact_mode: bool = False,
        transformer_options: dict | None = None,
        grid_hw: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        dtype = visual_embed.dtype
        dev = visual_embed.device

        if uniform_timestep:
            mod = _select_table_row(self.modulation_table, uniform_idx, dev)  # [6, D] FP32
            sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mod.unbind(dim=0)
            baked_bias = _select_table_row(self.xattn_bias_table, uniform_idx, dev)  # [D] FP32

            sa_in = _apply_adaln(
                visual_embed,
                sa_scale.view(1, 1, -1),
                sa_shift.view(1, 1, -1),
                exact_mode=exact_mode,
            )

            # Quantized INT8/W4A8: fuse residual inside CUTLASS epilogue, then fuse bias+AdaLN in Triton.
            # Dense BF16: linear_input_act does not fuse residual, so fuse gate*out + residual + bias + AdaLN in Triton!
            sa_fused_residual = (
                not exact_mode and _linear_supports_fused_residual(self.self_attention.out_layer, sa_in)
            )
            if sa_fused_residual:
                visual_embed = self.self_attention(
                    sa_in,
                    freqs_cis,
                    residual=visual_embed,
                    residual_scale=sa_gate.to(dtype=dtype).contiguous(),
                    exact_mode=False,
                    transformer_options=transformer_options,
                    grid_hw=grid_hw,
                )
                visual_embed, ff_in = _add_bias_and_adaln(
                    visual_embed, baked_bias, ff_scale, ff_shift, exact_mode=False
                )
            elif not exact_mode and _can_use_triton_adaln(visual_embed):
                attn_out = self.self_attention.compute_attention_out(
                    sa_in, freqs_cis, exact_mode=False, transformer_options=transformer_options, grid_hw=grid_hw
                )
                sa_out = self.self_attention.out_layer(attn_out)
                visual_embed, ff_in = _gated_residual_bias_and_adaln(
                    visual_embed, sa_out, sa_gate, baked_bias, ff_scale, ff_shift, exact_mode=False
                )
            else:
                visual_embed = self.self_attention(
                    sa_in,
                    freqs_cis,
                    residual=visual_embed,
                    residual_scale=sa_gate.to(dtype=dtype).contiguous(),
                    exact_mode=exact_mode,
                    transformer_options=transformer_options,
                    grid_hw=grid_hw,
                )
                visual_embed = (visual_embed.float() + baked_bias.view(1, 1, -1)).to(dtype=dtype)
                ff_in = _apply_adaln(
                    visual_embed,
                    ff_scale.view(1, 1, -1),
                    ff_shift.view(1, 1, -1),
                    exact_mode=exact_mode,
                )

            return self._feed_forward(
                ff_in,
                visual_embed,
                ff_gate.to(dtype=dtype).contiguous(),
                fast_gelu=fast_gelu,
                exact_mode=exact_mode,
            )

        mod = self.modulation_table.to(device=dev).index_select(0, timestep_indices)
        sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mod.unbind(dim=1)
        baked_bias = (
            self.xattn_bias_table.to(device=dev).index_select(0, timestep_indices).unsqueeze(1)
        )

        sa_in = _apply_adaln(
            visual_embed, sa_scale.unsqueeze(1), sa_shift.unsqueeze(1), exact_mode=exact_mode
        )
        visual_embed = self.self_attention(
            sa_in,
            freqs_cis,
            residual=visual_embed,
            residual_scale=sa_gate.to(dtype=dtype).unsqueeze(1),
            exact_mode=exact_mode,
            transformer_options=transformer_options,
            grid_hw=grid_hw,
        )
        visual_embed = (visual_embed.float() + baked_bias).to(dtype=dtype)
        ff_in = _apply_adaln(
            visual_embed, ff_scale.unsqueeze(1), ff_shift.unsqueeze(1), exact_mode=exact_mode
        )
        return self._feed_forward(
            ff_in,
            visual_embed,
            ff_gate.to(dtype=dtype).unsqueeze(1),
            fast_gelu=fast_gelu,
            exact_mode=exact_mode,
        )


class OutLayer(nn.Module):
    def __init__(
        self,
        model_dim: int,
        visual_dim: int,
        patch_size: tuple[int, int, int],
        num_timesteps: int,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.register_buffer(
            "modulation_table",
            torch.empty(num_timesteps, 2, model_dim, device=device, dtype=torch.float32),
        )
        self.out_layer = operations.Linear(
            model_dim,
            math.prod(patch_size) * visual_dim,
            bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        visual_embed: torch.Tensor,
        visual_shape: tuple[int, int, int, int],
        timestep_indices: torch.Tensor,
        *,
        uniform_timestep: bool = False,
        uniform_idx: int = 0,
        exact_mode: bool = False,
    ) -> torch.Tensor:
        if uniform_timestep:
            mod = _select_table_row(self.modulation_table, uniform_idx, visual_embed.device)
            shift, scale = mod.unbind(dim=0)
            visual_embed = _apply_adaln(
                visual_embed,
                scale.view(1, 1, -1),
                shift.view(1, 1, -1),
                exact_mode=exact_mode,
            )
        else:
            mod = self.modulation_table.to(device=visual_embed.device).index_select(0, timestep_indices)
            shift, scale = mod.unbind(dim=1)
            visual_embed = _apply_adaln(
                visual_embed,
                scale.unsqueeze(1),
                shift.unsqueeze(1),
                exact_mode=exact_mode,
            )
        x = self.out_layer(visual_embed)

        bsz, dur, height, width = visual_shape
        pt, ph, pw = self.patch_size
        out_dim = x.shape[-1] // (pt * ph * pw)
        # Matches Kandinsky5OutLayer: [B, T', H', W', out_dim, pt, ph, pw] -> [B, out_dim, T, H, W]
        x = x.view(bsz, dur, height, width, out_dim, pt, ph, pw)
        return (
            x.permute(0, 4, 1, 5, 2, 6, 3, 7)
            .flatten(2, 3)
            .flatten(3, 4)
            .flatten(4, 5)
        )


class KandinskyImageSR2Transformer(nn.Module):
    """Native ComfyUI Kandinsky-ImageSR-2.0 visual DiT."""

    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        patch_size: Sequence[int] = (1, 2, 2),
        model_dim: int = 2560,
        ff_dim: int = 10240,
        num_visual_blocks: int = 50,
        axes_dims: Sequence[int] = (32, 48, 48),
        baked_timesteps: Sequence[float] = DEFAULT_BAKED_TIMESTEPS,
        baked_latent_size: int = 128,
        scale_factor: Sequence[float] = (1.0, 1.0, 1.0),
        fused_qkv: bool = True,
        fast_gelu_fusion: bool = False,
        exact_mode: bool = False,
        flash_layout: Sequence[Sequence[int]] | None = None,
        dtype=None,
        device=None,
        operations=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.in_visual_dim = int(in_visual_dim)
        self.out_visual_dim = int(out_visual_dim)
        self.patch_size = tuple(int(v) for v in patch_size)
        self.model_dim = int(model_dim)
        self.ff_dim = int(ff_dim)
        self.num_visual_blocks = int(num_visual_blocks)
        self.axes_dims = tuple(int(v) for v in axes_dims)
        self.head_dim = sum(self.axes_dims)
        self.baked_timesteps = tuple(float(v) for v in baked_timesteps)
        self.baked_latent_size = int(baked_latent_size)
        self.scale_factor = tuple(float(v) for v in scale_factor)
        self.fused_qkv = bool(fused_qkv)
        self.fast_gelu_fusion = bool(fast_gelu_fusion)
        self.exact_mode = bool(exact_mode)
        self.dtype = dtype
        # Flash: per-block (heads, ff_dim), a bridge projection and 2D neighborhood attention.
        self.flash_layout = (
            tuple((int(heads), int(width)) for heads, width in flash_layout) if flash_layout is not None else None
        )
        if self.flash_layout is not None and (
            len(self.flash_layout) != self.num_visual_blocks or self.num_visual_blocks <= FLASH_BRIDGE_INDEX
        ):
            raise ValueError(
                f"Flash layout has {len(self.flash_layout)} entries for {self.num_visual_blocks} blocks "
                f"(needs one per block and more than {FLASH_BRIDGE_INDEX} blocks)"
            )
        if self.flash_layout is not None:
            block_shapes = self.flash_layout
            window = FLASH_NEIGHBORHOOD_WINDOW
        else:
            block_shapes = ((self.model_dim // self.head_dim, self.ff_dim),) * self.num_visual_blocks
            window = None

        num_t = len(self.baked_timesteps)
        self.visual_embeddings = VisualEmbeddings(
            self.in_visual_dim,
            self.model_dim,
            self.patch_size,
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.visual_transformer_blocks = nn.ModuleList(
            [
                KandinskyImageSR2Block(
                    self.model_dim,
                    block_ff_dim,
                    self.head_dim,
                    num_t,
                    fused_qkv=self.fused_qkv,
                    num_heads=block_heads,
                    neighborhood_window=window,
                    device=device,
                    dtype=dtype,
                    operations=operations,
                )
                for block_heads, block_ff_dim in block_shapes
            ]
        )
        if self.flash_layout is not None:
            self.bridge = operations.Linear(
                self.model_dim, self.model_dim, bias=False, device=device, dtype=dtype
            )
            self.register_buffer(
                "bridge_bias", torch.empty(self.model_dim, device=device, dtype=torch.float32)
            )
        else:
            self.bridge = None
            self.bridge_bias = None
        self.out_layer = OutLayer(
            self.model_dim,
            self.out_visual_dim,
            self.patch_size,
            num_t,
            device=device,
            dtype=dtype,
            operations=operations,
        )

    def resolve_timestep_index(self, timestep: float) -> int:
        best_idx = -1
        best_dist = float("inf")
        for idx, value in enumerate(self.baked_timesteps):
            dist = abs(timestep - value)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_dist > 1e-6:
            raise ValueError(
                f"timestep {timestep} is not in baked_timesteps: {list(self.baked_timesteps)}"
            )
        return best_idx

    def _timestep_indices(self, timestep: torch.Tensor) -> torch.Tensor:
        if timestep.dtype in (torch.int32, torch.int64):
            return timestep.to(dtype=torch.long)
        values = timestep.detach().float().cpu().tolist()
        if isinstance(values, float):
            values = [values]
        indices = []
        for raw in values:
            t_val = raw / 1000.0 if raw > 1.0 else raw
            indices.append(self.resolve_timestep_index(t_val))
        return torch.tensor(indices, device=timestep.device, dtype=torch.long)

    def _apply_bridge(self, visual_embed: torch.Tensor) -> torch.Tensor:
        """Flash residual bridge before block 35: ``x + bridge(x) + bridge_bias`` in FP32."""
        bias = self.bridge_bias.to(device=visual_embed.device)
        out = visual_embed.float() + self.bridge(visual_embed).float() + bias
        return out.to(dtype=visual_embed.dtype)

    def _forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        freqs_cis: torch.Tensor | None = None,
        transformer_options: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        opts = dict(transformer_options) if transformer_options else {}
        original_dims = x.ndim
        if original_dims == 4:
            x = x.unsqueeze(2)
        bsz, _, dur, height, width = x.shape

        timestep_indices = self._timestep_indices(timestep)
        uniform_timestep = bool(
            timestep_indices.numel() == 1 or (timestep_indices == timestep_indices[0]).all().item()
        )
        uniform_idx = int(timestep_indices[0].item()) if uniform_timestep else 0

        visual_embed = self.visual_embeddings(x)
        visual_shape = (
            bsz,
            visual_embed.shape[1],
            visual_embed.shape[2],
            visual_embed.shape[3],
        )
        visual_embed = visual_embed.flatten(1, 3)

        if freqs_cis is None:
            freqs_cis = build_rope_3d(
                visual_shape[1],
                visual_shape[2],
                visual_shape[3],
                axes_dims=self.axes_dims,
                scale_factor=self.scale_factor,
                device=x.device,
            )

        grid_hw = None
        if self.flash_layout is not None:
            if visual_shape[1] != 1:
                raise ValueError("Kandinsky-ImageSR-2.0 Flash neighborhood attention needs a single frame")
            grid_hw = (visual_shape[2], visual_shape[3])

        exact_mode = bool(opts.get("exact_mode", self.exact_mode))
        fast_gelu = False if exact_mode else bool(opts.get("fast_gelu_fusion", self.fast_gelu_fusion))
        opts["total_blocks"] = self.num_visual_blocks
        opts["block_type"] = "visual"

        prefetch_queue = None
        if (
            _model_prefetch is not None
            and x.device.type == "cuda"
            and opts.get("prefetch_dynamic_vbars", True)
        ):
            prefetch_opts = dict(opts)
            prefetch_opts["prefetch_dynamic_vbars"] = True
            units = list(self.visual_transformer_blocks) + [self.out_layer]
            prefetch_queue = _model_prefetch.make_prefetch_queue(units, x.device, prefetch_opts)

        try:
            for i, block in enumerate(self.visual_transformer_blocks):
                opts["block_index"] = i
                if prefetch_queue is not None:
                    _model_prefetch.prefetch_queue_pop(
                        prefetch_queue, x.device, block, visual_embed.dtype
                    )
                if self.bridge is not None and i == FLASH_BRIDGE_INDEX:
                    visual_embed = self._apply_bridge(visual_embed)
                visual_embed = block(
                    visual_embed,
                    freqs_cis,
                    timestep_indices,
                    uniform_timestep=uniform_timestep,
                    uniform_idx=uniform_idx,
                    fast_gelu=fast_gelu,
                    exact_mode=exact_mode,
                    transformer_options=opts,
                    grid_hw=grid_hw,
                )

            if prefetch_queue is not None:
                _model_prefetch.prefetch_queue_pop(
                    prefetch_queue, x.device, self.out_layer, visual_embed.dtype
                )
            out = self.out_layer(
                visual_embed,
                visual_shape,
                timestep_indices,
                uniform_timestep=uniform_timestep,
                uniform_idx=uniform_idx,
                exact_mode=exact_mode,
            )
        finally:
            if prefetch_queue is not None and len(prefetch_queue) > 0:
                if len(prefetch_queue) > 2:
                    del prefetch_queue[1:-1]
                _model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None)

        if original_dims == 4:
            out = out.squeeze(2)
        return out

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        freqs_cis: torch.Tensor | None = None,
        transformer_options: dict | None = None,
        **kwargs,
    ) -> torch.Tensor:
        opts = transformer_options or {}
        return comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(
                comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, opts
            ),
        ).execute(x, timestep, freqs_cis=freqs_cis, transformer_options=opts, **kwargs)
