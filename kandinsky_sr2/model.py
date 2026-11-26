"""Native ComfyUI model implementation for Kandinsky-ImageSR-2.0.

Uses ComfyUI operations, comfy-kitchen fused AdaLN and in-place QK-RMSNorm+RoPE,
fused linear+residual epilogues via ``comfy.ops.linear_input_act``, and opaque
ComfyUI attention dispatch (``ComfyAttention`` / ``optimized_attention``).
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

DEFAULT_BAKED_TIMESTEPS: tuple[float, ...] = (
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

DEFAULT_TIMESTEPS: dict[int, float] = {2: 0.15, 4: 0.244}

CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}

VAE_SCALING_FACTOR: float = 0.3611
LAYERNORM_EPS: float = 1e-5
RMSNORM_EPS: float = float(torch.finfo(torch.float32).eps)


def _get_freqs(dim: int, max_period: float = 10000.0, device: torch.device | None = None) -> torch.Tensor:
    return torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=dim, device=device, dtype=torch.float32)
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
    """Build interleaved 3D RoPE matrix matching Kandinsky5RoPE3D.

    Returns shape ``[1, duration * height * width, 1, head_dim // 2, 2, 2]`` in FP32,
    directly compatible with ``comfy.quant_ops.ck.rms_rope_`` on token-major ``[B, N, H, D]``.
    """
    pos_t = torch.arange(duration, device=device, dtype=torch.float32) / float(scale_factor[0])
    pos_h = torch.arange(height, device=device, dtype=torch.float32) / float(scale_factor[1])
    pos_w = torch.arange(width, device=device, dtype=torch.float32) / float(scale_factor[2])

    args_t = torch.outer(pos_t, _get_freqs(int(axes_dims[0]) // 2, max_period, device=device))
    args_h = torch.outer(pos_h, _get_freqs(int(axes_dims[1]) // 2, max_period, device=device))
    args_w = torch.outer(pos_w, _get_freqs(int(axes_dims[2]) // 2, max_period, device=device))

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
    rope = rope.view(1, duration * height * width, 1, -1, 2, 2)
    return rope.contiguous()


def _apply_adaln(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Adaptive LayerNorm with eps=1e-5 matching PyTorch nn.LayerNorm."""
    if comfy.quant_ops._CK_AVAILABLE and not comfy.model_management.in_training:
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head RMSNorm + interleaved 3D RoPE on token-major [B, N, H, D] tensors."""
    can_use_kitchen = (
        comfy.quant_ops._CK_AVAILABLE
        and not comfy.model_management.in_training
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] >= 32
        and q.shape[-1] % 32 == 0
    )
    if can_use_kitchen:
        with query_norm.cast_weight(q) as (q_scale, _), key_norm.cast_weight(k) as (k_scale, _):
            comfy.quant_ops.ck.rms_rope_(q, k, freqs_cis, q_scale, k_scale, RMSNORM_EPS)
        return q, k

    with query_norm.cast_weight(q) as (q_scale, _), key_norm.cast_weight(k) as (k_scale, _):
        q_f = F.rms_norm(q.float(), (q.shape[-1],), q_scale.float(), RMSNORM_EPS)
        k_f = F.rms_norm(k.float(), (k.shape[-1],), k_scale.float(), RMSNORM_EPS)
    q_out = _apply_rope_eager(q_f, freqs_cis).to(dtype=q.dtype)
    k_out = _apply_rope_eager(k_f, freqs_cis).to(dtype=k.dtype)
    return q_out, k_out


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
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.num_heads = num_channels // head_dim
        self.head_dim = head_dim
        self.fused_qkv = fused_qkv

        if fused_qkv:
            self.to_qkv = operations.Linear(
                num_channels, num_channels * 3, bias=True, device=device, dtype=dtype
            )
        else:
            self.to_query = operations.Linear(
                num_channels, num_channels, bias=True, device=device, dtype=dtype
            )
            self.to_key = operations.Linear(
                num_channels, num_channels, bias=True, device=device, dtype=dtype
            )
            self.to_value = operations.Linear(
                num_channels, num_channels, bias=True, device=device, dtype=dtype
            )

        self.query_norm = operations.RMSNorm(head_dim, eps=RMSNORM_EPS, device=device, dtype=dtype)
        self.key_norm = operations.RMSNorm(head_dim, eps=RMSNORM_EPS, device=device, dtype=dtype)
        self.out_layer = operations.Linear(
            num_channels, num_channels, bias=True, device=device, dtype=dtype
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        residual: torch.Tensor,
        residual_scale: torch.Tensor,
        transformer_options: dict | None = None,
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

        q, k = _apply_qk_norm_rope(q, k, freqs_cis, self.query_norm, self.key_norm)

        q_c = AttentionTensorContainer(q.transpose(1, 2))
        k_c = AttentionTensorContainer(k.transpose(1, 2))
        v_c = AttentionTensorContainer(v.transpose(1, 2))
        attn_out = optimized_attention(
            q_c,
            k_c,
            v_c,
            heads=self.num_heads,
            preferred_attention=self.comfy_attention,
            skip_reshape=True,
            transformer_options=transformer_options or {},
        )
        if residual_scale.ndim == 1:
            return comfy.ops.linear_input_act(
                self.out_layer,
                attn_out,
                None,
                residual=residual,
                residual_scale=residual_scale,
            )
        return torch.addcmul(residual, self.out_layer(attn_out), residual_scale)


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
        fast_gelu: bool = False,
    ) -> torch.Tensor:
        hidden = self.in_layer(x)
        if residual_scale.ndim == 1:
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
        hidden = F.gelu(hidden, approximate="tanh" if fast_gelu else "none")
        return torch.addcmul(residual, self.out_layer(hidden), residual_scale)


class KandinskyImageSR2Block(nn.Module):
    """Pre-baked Kandinsky-ImageSR-2.0 visual block with folded FP32 modulation table."""

    def __init__(
        self,
        model_dim: int,
        ff_dim: int,
        head_dim: int,
        num_timesteps: int,
        fused_qkv: bool = True,
        dtype=None,
        device=None,
        operations=None,
    ) -> None:
        super().__init__()
        self.self_attention = KandinskyImageSR2Attention(
            model_dim,
            head_dim,
            fused_qkv=fused_qkv,
            device=device,
            dtype=dtype,
            operations=operations,
        )
        self.feed_forward = KandinskyImageSR2FeedForward(
            model_dim, ff_dim, device=device, dtype=dtype, operations=operations
        )
        # Bit-exact folded visual_modulation(time_embed_table): [T, 6, model_dim]
        # Order along dim 1: (sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate)
        self.register_buffer(
            "modulation_table",
            torch.empty(num_timesteps, 6, model_dim, device=device, dtype=torch.float32),
        )
        self.register_buffer(
            "xattn_bias_table",
            torch.empty(num_timesteps, model_dim, device=device, dtype=torch.float32),
        )

    def forward(
        self,
        visual_embed: torch.Tensor,
        freqs_cis: torch.Tensor,
        timestep_indices: torch.Tensor,
        uniform_timestep: bool = False,
        fast_gelu: bool = False,
        transformer_options: dict | None = None,
    ) -> torch.Tensor:
        dtype = visual_embed.dtype
        if uniform_timestep:
            mod = self.modulation_table.to(device=visual_embed.device)[timestep_indices[0]]  # [6, D]
            sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mod.unbind(dim=0)
            sa_scale_arg = sa_scale.view(1, 1, -1)
            sa_shift_arg = sa_shift.view(1, 1, -1)
            sa_gate_arg = sa_gate.to(dtype=dtype).contiguous()  # 1D [D] for CUTLASS fused residual epilogue
            ff_scale_arg = ff_scale.view(1, 1, -1)
            ff_shift_arg = ff_shift.view(1, 1, -1)
            ff_gate_arg = ff_gate.to(dtype=dtype).contiguous()  # 1D [D]
            baked_bias = self.xattn_bias_table.to(device=visual_embed.device)[timestep_indices[0]].view(1, 1, -1)
        else:
            mod = self.modulation_table.to(device=visual_embed.device).index_select(0, timestep_indices)
            sa_shift, sa_scale, sa_gate, ff_shift, ff_scale, ff_gate = mod.unbind(dim=1)
            sa_scale_arg = sa_scale.unsqueeze(1)
            sa_shift_arg = sa_shift.unsqueeze(1)
            sa_gate_arg = sa_gate.to(dtype=dtype).unsqueeze(1)
            ff_scale_arg = ff_scale.unsqueeze(1)
            ff_shift_arg = ff_shift.unsqueeze(1)
            ff_gate_arg = ff_gate.to(dtype=dtype).unsqueeze(1)
            baked_bias = (
                self.xattn_bias_table.to(device=visual_embed.device)
                .index_select(0, timestep_indices)
                .unsqueeze(1)
            )

        sa_in = _apply_adaln(visual_embed, sa_scale_arg, sa_shift_arg)
        visual_embed = self.self_attention(
            sa_in,
            freqs_cis,
            residual=visual_embed,
            residual_scale=sa_gate_arg,
            transformer_options=transformer_options,
        )

        visual_embed = (visual_embed.float() + baked_bias).to(dtype=dtype)

        ff_in = _apply_adaln(visual_embed, ff_scale_arg, ff_shift_arg)
        return self.feed_forward(
            ff_in,
            residual=visual_embed,
            residual_scale=ff_gate_arg,
            fast_gelu=fast_gelu,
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
    ) -> torch.Tensor:
        mod = self.modulation_table.to(device=visual_embed.device).index_select(0, timestep_indices)
        shift, scale = mod.unbind(dim=1)
        visual_embed = _apply_adaln(visual_embed, scale.unsqueeze(1), shift.unsqueeze(1))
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
    """Hyper-optimized native Kandinsky-ImageSR-2.0 visual DiT."""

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
        self.dtype = dtype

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
                    self.ff_dim,
                    self.head_dim,
                    num_t,
                    fused_qkv=self.fused_qkv,
                    device=device,
                    dtype=dtype,
                    operations=operations,
                )
                for _ in range(self.num_visual_blocks)
            ]
        )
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

        fast_gelu = bool(opts.get("fast_gelu_fusion", self.fast_gelu_fusion))
        opts["total_blocks"] = self.num_visual_blocks
        opts["block_type"] = "visual"
        for i, block in enumerate(self.visual_transformer_blocks):
            opts["block_index"] = i
            visual_embed = block(
                visual_embed,
                freqs_cis,
                timestep_indices,
                uniform_timestep=uniform_timestep,
                fast_gelu=fast_gelu,
                transformer_options=opts,
            )

        out = self.out_layer(visual_embed, visual_shape, timestep_indices)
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
