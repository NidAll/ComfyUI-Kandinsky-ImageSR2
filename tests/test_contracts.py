"""Contract, parity, quantization, VAE-immutability, and tiling tests for ComfyUI-Kandinsky-ImageSR2.

Runs on synthetic checkpoints (no model weight downloads). Core tests run with stock
ComfyUI Python alone; optional Diffusers and quantizer tests run when those packages
are available. Supports both CPU and CUDA (via `--cuda`) validation.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
for p in (str(ROOT), str(COMFY_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Optional sibling fallback only if native_quantizer is not already installed in the environment.
try:
    import native_quantizer  # noqa: F401
except ImportError:
    _sibling_quant = COMFY_ROOT.parent / "comfyui_quantizer_v2"
    if _sibling_quant.is_dir() and str(_sibling_quant) not in sys.path:
        sys.path.insert(0, str(_sibling_quant))

USE_CUDA = "--cuda" in sys.argv
import comfy.options

comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0]] + ([] if USE_CUDA else ["--cpu"])

import comfy.model_management
import comfy.ops
import comfy.quant_ops

try:
    from diffusers.models.transformers.transformer_kandinsky import (
        Kandinsky5Attention,
        Kandinsky5FeedForward,
        Kandinsky5Modulation,
        Kandinsky5OutLayer,
        Kandinsky5RoPE3D,
        Kandinsky5VisualEmbeddings,
        fractal_flatten,
        fractal_unflatten,
    )

    _HAS_DIFFUSERS = True
except ImportError:
    _HAS_DIFFUSERS = False

try:
    from scripts.quantize import (
        _discover_source_files,
        build_folded_bf16_state_dict,
        run_quantized_export,
        verify_protected_tensors,
    )

    _HAS_QUANTIZER = True
except ImportError:
    _HAS_QUANTIZER = False

from kandinsky_sr2.integration import (
    KandinskyImageSR2LatentFormat,
    KandinskyImageSR2Model,
    load_model,
)
import kandinsky_sr2.model as sr2_model
from kandinsky_sr2.model import (
    DEFAULT_BAKED_TIMESTEPS,
    FLASH_BRIDGE_INDEX,
    LEGACY_BAKED_TIMESTEPS,
    KandinskyImageSR2Transformer,
    VAE_SCALING_FACTOR,
    _add_bias_and_adaln,
    _gated_residual_bias_and_adaln,
    build_rope_3d,
    neighborhood_attention,
    neighborhood_window_size,
)
from kandinsky_sr2.nodes import KandinskyImageSR2Upscale
from kandinsky_sr2.nodes_masked_dual import KandinskyImageSR2MaskedDualUpscale, upscale_images_masked_dual
from kandinsky_sr2.tiling import (
    VAE_DECODE_MODES,
    _decode_tile_grid,
    _decoder_view_context,
    _fp16_encoder_attention,
    _has_kitchen_vae_ops,
    _supports_kitchen_fp16_conv3d,
    boundary_aware_window,
    even_tile_grid,
    pad_to_min_tile,
    resolve_timestep,
    tile_positions,
    upscale_images,
)


def _make_synthetic_folded_bf16_checkpoint(
    path: Path,
    *,
    model_dim: int = 256,
    ff_dim: int = 512,
    num_blocks: int = 2,
    baked_latent_size: int = 16,
    fused_qkv: bool = True,
    baked_timesteps: tuple[float, ...] = DEFAULT_BAKED_TIMESTEPS,
    with_metadata: bool = True,
) -> None:
    torch.manual_seed(7)
    head_dim = 128
    nt = len(baked_timesteps)
    sd: dict[str, torch.Tensor] = {
        "visual_embeddings.in_layer.weight": (torch.randn(model_dim, 64) * 0.02).to(torch.bfloat16),
        "visual_embeddings.in_layer.bias": torch.zeros(model_dim, dtype=torch.bfloat16),
        "out_layer.modulation_table": torch.randn(nt, 2, model_dim, dtype=torch.float32) * 0.05,
        "out_layer.out_layer.weight": (torch.randn(64, model_dim) * 0.02).to(torch.bfloat16),
        "out_layer.out_layer.bias": torch.zeros(64, dtype=torch.bfloat16),
    }
    for i in range(num_blocks):
        p = f"visual_transformer_blocks.{i}."
        if fused_qkv:
            sd[p + "self_attention.to_qkv.weight"] = (torch.randn(3 * model_dim, model_dim) * 0.02).to(torch.bfloat16)
            sd[p + "self_attention.to_qkv.bias"] = torch.zeros(3 * model_dim, dtype=torch.bfloat16)
        else:
            for k in ("to_query", "to_key", "to_value"):
                sd[p + f"self_attention.{k}.weight"] = (torch.randn(model_dim, model_dim) * 0.02).to(torch.bfloat16)
                sd[p + f"self_attention.{k}.bias"] = torch.zeros(model_dim, dtype=torch.bfloat16)
        sd[p + "self_attention.query_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        sd[p + "self_attention.key_norm.weight"] = torch.ones(head_dim, dtype=torch.bfloat16)
        sd[p + "self_attention.out_layer.weight"] = (torch.randn(model_dim, model_dim) * 0.02).to(torch.bfloat16)
        sd[p + "self_attention.out_layer.bias"] = torch.zeros(model_dim, dtype=torch.bfloat16)
        sd[p + "feed_forward.in_layer.weight"] = (torch.randn(ff_dim, model_dim) * 0.02).to(torch.bfloat16)
        sd[p + "feed_forward.out_layer.weight"] = (torch.randn(model_dim, ff_dim) * 0.02).to(torch.bfloat16)
        sd[p + "modulation_table"] = torch.randn(nt, 6, model_dim, dtype=torch.float32) * 0.05
        sd[p + "xattn_bias_table"] = torch.randn(nt, model_dim, dtype=torch.float32) * 0.02

    cfg = {
        "in_visual_dim": 16,
        "out_visual_dim": 16,
        "patch_size": [1, 2, 2],
        "model_dim": model_dim,
        "ff_dim": ff_dim,
        "num_visual_blocks": num_blocks,
        "axes_dims": [32, 48, 48],
        "baked_timesteps": list(baked_timesteps),
        "baked_latent_size": baked_latent_size,
        "scale_factor": [1.0, 1.0, 1.0],
        "fused_qkv": fused_qkv,
        "folded_modulation": True,
    }
    if not with_metadata:
        cfg = {"baked_latent_size": baked_latent_size}
    save_file(sd, str(path), metadata={"kandinsky_imagesr2_config": json.dumps(cfg)})


def _make_synthetic_upstream_flash_checkpoint(
    path: Path,
    *,
    model_dim: int = 256,
    layout_metadata: list[list[int]] | None = None,
    with_metadata: bool = True,
) -> list[list[int]]:
    """Tiny 47-block Flash checkpoint in upstream naming (qkv, BF16 tables, bridge, time_embed_table).

    ``with_metadata=False`` mirrors the upstream BF16 Diffusers file, whose config lives in config.json.
    """
    torch.manual_seed(11)
    head_dim, time_dim, num_blocks = 128, 32, 47
    nt = len(DEFAULT_BAKED_TIMESTEPS)
    layout = [[1 + (i % 2), 256 * (1 + i % 3)] for i in range(num_blocks)]
    sd: dict[str, torch.Tensor] = {
        "visual_embeddings.in_layer.weight": (torch.randn(model_dim, 64) * 0.02).to(torch.bfloat16),
        "visual_embeddings.in_layer.bias": torch.zeros(model_dim, dtype=torch.bfloat16),
        "out_layer.modulation.out_layer.weight": torch.randn(2 * model_dim, time_dim) * 0.02,
        "out_layer.modulation.out_layer.bias": torch.zeros(2 * model_dim),
        "out_layer.out_layer.weight": (torch.randn(64, model_dim) * 0.02).to(torch.bfloat16),
        "out_layer.out_layer.bias": torch.zeros(64, dtype=torch.bfloat16),
        "time_embed_table": torch.randn(nt, time_dim),
        "bridge.weight": (torch.randn(model_dim, model_dim) * 0.02).to(torch.bfloat16),
        "bridge_bias": torch.randn(model_dim) * 0.01,
    }
    for i, (heads, width) in enumerate(layout):
        p = f"visual_transformer_blocks.{i}."
        inner = heads * head_dim
        sd[p + "self_attention.qkv.weight"] = (torch.randn(3 * inner, model_dim) * 0.02).to(torch.bfloat16)
        sd[p + "self_attention.qkv.bias"] = torch.zeros(3 * inner, dtype=torch.bfloat16)
        sd[p + "self_attention.query_norm.weight"] = torch.ones(head_dim)
        sd[p + "self_attention.key_norm.weight"] = torch.ones(head_dim)
        sd[p + "self_attention.out_layer.weight"] = (torch.randn(model_dim, inner) * 0.02).to(torch.bfloat16)
        sd[p + "self_attention.out_layer.bias"] = torch.zeros(model_dim, dtype=torch.bfloat16)
        sd[p + "feed_forward.in_layer.weight"] = (torch.randn(width, model_dim) * 0.02).to(torch.bfloat16)
        sd[p + "feed_forward.out_layer.weight"] = (torch.randn(model_dim, width) * 0.02).to(torch.bfloat16)
        sd[p + "visual_modulation_table"] = (torch.randn(nt, 6 * model_dim) * 0.05).to(torch.bfloat16)
        sd[p + "xattn_bias_table"] = torch.randn(nt, model_dim) * 0.02
    cfg = {
        "attention_type": "regular",
        "axes_dims": [32, 48, 48],
        "baked_latent_size": 128,
        "baked_timesteps": list(DEFAULT_BAKED_TIMESTEPS),
        "baked_visual_modulation": True,
        "flash_layout": layout if layout_metadata is None else layout_metadata,
        "in_visual_dim": 16,
        "model_dim": model_dim,
        "num_visual_blocks": num_blocks,
        "out_visual_dim": 16,
        "patch_size": [1, 2, 2],
        "time_dim": time_dim,
        "visual_cond": False,
    }
    metadata = {"kandinsky-imagesr.transformer_config": json.dumps(cfg)} if with_metadata else None
    save_file(sd, str(path), metadata=metadata)
    return layout


class _FakeVAE:
    """Deterministic identity-like mock VAE (CPU/non-accelerated fallback path)."""

    def __init__(self, latent_size: int = 16):
        self.latent_size = latent_size
        self.latent_channels = 16
        self.downscale_ratio = 8
        self.upscale_ratio = 8
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, image_bhwc: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        x = image_bhwc.permute(0, 3, 1, 2).float()
        pooled = F.avg_pool2d(x, kernel_size=8, stride=8)
        return pooled.repeat(1, 6, 1, 1)[:, :16].contiguous()

    def decode(self, latent_nchw: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        rgb = latent_nchw[:, :3].float()
        up = F.interpolate(rgb, scale_factor=8, mode="nearest")
        return up.permute(0, 2, 3, 1).contiguous()


class _FakeAcceleratedEncoder(nn.Module):
    def __init__(self, dtype: torch.dtype, *, inject_fp16_nan_once: bool = False):
        super().__init__()
        self.fused_norm = False
        self._inject_fp16_nan_once = inject_fp16_nan_once
        self.encode_dtypes_seen: list[torch.dtype] = []
        self.conv_in = comfy.ops.disable_weight_init.Conv2d(3, 16, kernel_size=3, padding=1, dtype=dtype)
        self.seen_conv_ids: list[int] = []
        with torch.no_grad():
            self.conv_in.weight.fill_(1e-7)
            self.conv_in.weight[0, 0, 1, 1] = 1.0
            self.conv_in.weight[1, 1, 1, 1] = 1.0
            self.conv_in.weight[2, 2, 1, 1] = 1.0
            self.conv_in.bias.fill_(3e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_conv_ids.append(id(self.conv_in))
        self.encode_dtypes_seen.append(x.dtype)
        h = F.avg_pool2d(self.conv_in(x), kernel_size=8, stride=8)
        if self._inject_fp16_nan_once and self.encode_dtypes_seen == [torch.float16]:
            return torch.full_like(h, float("nan"))
        return h


class _FakeAcceleratedDecoder(nn.Module):
    def __init__(self, dtype: torch.dtype, *, inject_fp16_nan_once: bool = False):
        super().__init__()
        self.fused_norm = False
        self.conv_in = comfy.ops.disable_weight_init.Conv2d(16, 3, kernel_size=3, padding=1, dtype=dtype)
        self.norm_out = comfy.ops.disable_weight_init.GroupNorm(1, 3, dtype=dtype)
        self._inject_fp16_nan_once = inject_fp16_nan_once
        self.nan_events: list[bool] = []
        self.decode_dtypes_seen: list[torch.dtype] = []
        self.fused_flags_seen: list[bool] = []
        self.seen_conv_ids: list[int] = []
        with torch.no_grad():
            # Include subnormal-in-FP16 values (< 6e-8) so any lossy in-place FP16 cast is caught!
            self.conv_in.weight.fill_(1e-8)
            self.conv_in.weight[0, 0, 1, 1] = 1.0
            self.conv_in.weight[1, 1, 1, 1] = 1.0
            self.conv_in.weight[2, 2, 1, 1] = 1.0
            self.conv_in.bias.fill_(2e-8)
            self.norm_out.weight.fill_(1.0)
            self.norm_out.bias.fill_(1e-8)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        self.seen_conv_ids.append(id(self.conv_in))
        self.decode_dtypes_seen.append(z.dtype)
        self.fused_flags_seen.append(bool(self.fused_norm))
        h = self.conv_in(z)
        h = F.interpolate(h, scale_factor=8, mode="nearest")
        if self._inject_fp16_nan_once and not self.nan_events and z.dtype == torch.float16:
            self.nan_events.append(True)
            return torch.full_like(h, float("nan"))
        return h


class _FakeFirstStageModel(nn.Module):
    def __init__(self, dtype: torch.dtype, *, inject_fp16_nan_once: bool = False):
        super().__init__()
        self.encoder = _FakeAcceleratedEncoder(dtype, inject_fp16_nan_once=inject_fp16_nan_once)
        self.decoder = _FakeAcceleratedDecoder(dtype, inject_fp16_nan_once=inject_fp16_nan_once)
        self.quant_conv = nn.Identity()
        self.post_quant_conv = nn.Identity()
        self.bn = None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_conv(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))


class _FakeAcceleratedVAE:
    """Mimics a real ComfyUI FLUX.1 AutoencodingEngine on CUDA to exercise shallow views and NaN retry."""

    def __init__(self, device: torch.device, weight_dtype: torch.dtype = torch.float32, *, inject_fp16_nan_once: bool = False):
        self.device = device
        self.vae_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.latent_channels = 16
        self.downscale_ratio = 8
        self.upscale_ratio = 8
        self.first_stage_model = _FakeFirstStageModel(weight_dtype, inject_fp16_nan_once=inject_fp16_nan_once).to(device)
        self.patcher = comfy.model_patcher.ModelPatcher(
            self.first_stage_model, load_device=device, offload_device=torch.device("cpu")
        )


if _HAS_DIFFUSERS:

    class _ReferenceBakedBlock(nn.Module):
        """Copy of KandinskyImageSRBakedBlock from kandinskylab/kandinsky-image-sr."""

        def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int, num_timesteps: int):
            super().__init__()
            self.visual_modulation = Kandinsky5Modulation(time_dim, model_dim, 9)
            self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.self_attention = Kandinsky5Attention(model_dim, head_dim)
            self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)
            self.register_buffer("xattn_bias_table", torch.randn(num_timesteps, model_dim, dtype=torch.float32) * 0.05)

        def forward(self, visual_embed, time_embed, rope, timestep_indices):
            self_attn_params, _, ff_params = torch.chunk(
                self.visual_modulation(time_embed).unsqueeze(dim=1), 3, dim=-1
            )
            shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
            visual_out = (
                self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()
            ).type_as(visual_embed)
            visual_out = self.self_attention(visual_out, rotary_emb=rope, sparse_params=None)
            visual_embed = (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)

            baked_bias = self.xattn_bias_table.index_select(0, timestep_indices).unsqueeze(1)
            visual_embed = (visual_embed.float() + baked_bias).type_as(visual_embed)

            shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
            visual_out = (
                self.feed_forward_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()
            ).type_as(visual_embed)
            visual_out = self.feed_forward(visual_out)
            return (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)

    class _ReferenceBakedTransformer(nn.Module):
        def __init__(
            self,
            in_visual_dim: int = 16,
            out_visual_dim: int = 16,
            time_dim: int = 64,
            patch_size: tuple[int, int, int] = (1, 2, 2),
            model_dim: int = 256,
            ff_dim: int = 512,
            num_visual_blocks: int = 2,
            axes_dims: tuple[int, int, int] = (32, 48, 48),
            baked_timesteps: tuple[float, ...] = DEFAULT_BAKED_TIMESTEPS,
            baked_latent_size: int = 16,
        ):
            super().__init__()
            head_dim = sum(axes_dims)
            self.baked_timesteps = tuple(float(v) for v in baked_timesteps)
            self.baked_latent_size = baked_latent_size
            self.patch_size = patch_size
            self.visual_embeddings = Kandinsky5VisualEmbeddings(in_visual_dim, model_dim, patch_size)
            self.visual_rope_embeddings = Kandinsky5RoPE3D(axes_dims)
            self.visual_transformer_blocks = nn.ModuleList(
                [
                    _ReferenceBakedBlock(model_dim, time_dim, ff_dim, head_dim, len(self.baked_timesteps))
                    for _ in range(num_visual_blocks)
                ]
            )
            self.out_layer = Kandinsky5OutLayer(model_dim, time_dim, out_visual_dim, patch_size)
            self.register_buffer("time_embed_table", torch.randn(len(self.baked_timesteps), time_dim, dtype=torch.float32))
            for blk in self.visual_transformer_blocks:
                nn.init.normal_(blk.visual_modulation.out_layer.weight, std=0.05)
                nn.init.normal_(blk.visual_modulation.out_layer.bias, std=0.05)
            nn.init.normal_(self.out_layer.modulation.out_layer.weight, std=0.05)
            nn.init.normal_(self.out_layer.modulation.out_layer.bias, std=0.05)

        def forward(self, hidden_states_nchw: torch.Tensor, timestep_idx: int) -> torch.Tensor:
            hs = hidden_states_nchw.permute(0, 2, 3, 1).unsqueeze(1)
            bsz, dur, height, width, _ = hs.shape
            t_indices = torch.full((bsz,), timestep_idx, device=hs.device, dtype=torch.long)
            time_embed = self.time_embed_table.index_select(0, t_indices)
            visual_embed = self.visual_embeddings(hs)
            visual_shape = visual_embed.shape[:-1]
            pt, ph, pw = self.patch_size
            rope_pos = (
                torch.arange(dur // pt, device=hs.device),
                torch.arange(height // ph, device=hs.device),
                torch.arange(width // pw, device=hs.device),
            )
            visual_rope = self.visual_rope_embeddings(visual_shape, rope_pos, (1.0, 1.0, 1.0))
            visual_embed, visual_rope = fractal_flatten(visual_embed, visual_rope, visual_shape, block_mask=False)
            for blk in self.visual_transformer_blocks:
                visual_embed = blk(visual_embed, time_embed, visual_rope, t_indices)
            visual_embed = fractal_unflatten(visual_embed, visual_shape, block_mask=False)
            out = self.out_layer(visual_embed, None, time_embed)
            return out.squeeze(1).permute(0, 3, 1, 2)

    def _export_sharded_reference(ref_model: _ReferenceBakedTransformer, root_dir: Path) -> Path:
        tf_dir = root_dir / "transformer"
        tf_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}
        for k in list(sd.keys()):
            if not any(tag in k for tag in ("modulation", "time_embed_table", "xattn_bias_table")):
                sd[k] = sd[k].to(torch.bfloat16)
        keys = list(sd.keys())
        mid = len(keys) // 2
        save_file({k: sd[k] for k in keys[:mid]}, str(tf_dir / "diffusion_pytorch_model-00001-of-00002.safetensors"))
        save_file({k: sd[k] for k in keys[mid:]}, str(tf_dir / "diffusion_pytorch_model-00002-of-00002.safetensors"))
        cfg = {
            "in_visual_dim": 16,
            "out_visual_dim": 16,
            "time_dim": int(ref_model.time_embed_table.shape[1]),
            "patch_size": list(ref_model.patch_size),
            "model_dim": int(ref_model.visual_embeddings.in_layer.out_features),
            "ff_dim": int(ref_model.visual_transformer_blocks[0].feed_forward.in_layer.out_features),
            "num_visual_blocks": len(ref_model.visual_transformer_blocks),
            "axes_dims": [32, 48, 48],
            "baked_timesteps": list(ref_model.baked_timesteps),
            "baked_latent_size": ref_model.baked_latent_size,
        }
        (tf_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        return tf_dir


class KandinskyImageSR2Contracts(unittest.TestCase):
    def test_latent_format_uses_scaling_only_no_shift(self):
        fmt = KandinskyImageSR2LatentFormat()
        z = torch.tensor([1.0, -2.0, 0.5])
        z_in = fmt.process_in(z)
        self.assertTrue(torch.allclose(z_in, z * VAE_SCALING_FACTOR, atol=1e-7))
        self.assertTrue(torch.allclose(fmt.process_out(z_in), z, atol=1e-6))

    def test_timestep_resolution_strings_and_floats(self):
        self.assertAlmostEqual(resolve_timestep(2, 4, "auto", DEFAULT_BAKED_TIMESTEPS), 0.15)
        self.assertAlmostEqual(resolve_timestep(4, 4, 0.0, DEFAULT_BAKED_TIMESTEPS), 0.244)
        self.assertAlmostEqual(resolve_timestep(4, 0, "auto", DEFAULT_BAKED_TIMESTEPS), 0.17)
        self.assertAlmostEqual(resolve_timestep(4, 8, "auto", DEFAULT_BAKED_TIMESTEPS), 0.38)
        self.assertAlmostEqual(resolve_timestep(4, 4, "0.21", DEFAULT_BAKED_TIMESTEPS), 0.21)
        self.assertAlmostEqual(resolve_timestep(4, 4, 0.21, DEFAULT_BAKED_TIMESTEPS), 0.21)
        with self.assertRaises(ValueError):
            resolve_timestep(4, 4, "0.12345", DEFAULT_BAKED_TIMESTEPS)

    def test_x1_timesteps_and_legacy_checkpoint_guidance(self):
        self.assertEqual(len(DEFAULT_BAKED_TIMESTEPS), 26)
        self.assertEqual(DEFAULT_BAKED_TIMESTEPS[7:], LEGACY_BAKED_TIMESTEPS)
        self.assertAlmostEqual(resolve_timestep(1, 4, "auto", DEFAULT_BAKED_TIMESTEPS), 0.05)
        self.assertAlmostEqual(resolve_timestep(1, 0, "auto", DEFAULT_BAKED_TIMESTEPS), 0.005)
        self.assertAlmostEqual(resolve_timestep(1, 8, "auto", DEFAULT_BAKED_TIMESTEPS), 0.118)
        # x2/x4 presets are unchanged by the x1 release.
        self.assertAlmostEqual(resolve_timestep(2, 4, "auto", LEGACY_BAKED_TIMESTEPS), 0.15)
        self.assertAlmostEqual(resolve_timestep(4, 4, "auto", LEGACY_BAKED_TIMESTEPS), 0.244)
        # Old 19-row checkpoints still serve x1 creativity 5-8, and explain how to get 0-4.
        self.assertAlmostEqual(resolve_timestep(1, 8, "auto", LEGACY_BAKED_TIMESTEPS), 0.118)
        with self.assertRaisesRegex(ValueError, "26-timestep"):
            resolve_timestep(1, 4, "auto", LEGACY_BAKED_TIMESTEPS)

    def test_x1_native_resolution_and_legacy_rowcount_inference(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for label, timesteps in (("x1", DEFAULT_BAKED_TIMESTEPS), ("legacy", LEGACY_BAKED_TIMESTEPS)):
                ckpt = Path(tmpdir) / f"{label}.safetensors"
                # No baked_timesteps in metadata: the loader must infer them from the table row count.
                _make_synthetic_folded_bf16_checkpoint(
                    ckpt, baked_latent_size=16, baked_timesteps=timesteps, with_metadata=False
                )
                patcher = load_model(ckpt, compute_dtype=torch.bfloat16)
                self.assertEqual(patcher.model.diffusion_model.baked_timesteps, timesteps)

            patcher = load_model(Path(tmpdir) / "x1.safetensors", compute_dtype=torch.bfloat16)
            with torch.no_grad():
                patcher.model.diffusion_model.out_layer.out_layer.weight.zero_()
                patcher.model.diffusion_model.out_layer.out_layer.bias.zero_()
            img = torch.rand(1, 200, 168, 3, dtype=torch.float32)
            orig_interp = F.interpolate
            calls = []

            def _spy(*args, **kwargs):
                if kwargs.get("mode") == "bicubic":
                    calls.append(kwargs.get("size"))
                return orig_interp(*args, **kwargs)

            for mode in ("fast_pixel_blend", "fast_latent_blend"):
                with patch.object(F, "interpolate", _spy):
                    out = upscale_images(
                        patcher, _FakeVAE(latent_size=16), img, upscale_factor=1, creativity=4,
                        overlap=0.25, vae_decode_mode=mode,
                    )
                self.assertEqual(tuple(out.shape), (1, 200, 168, 3), mode)
                self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(calls, [], "x1 must not resample tiles")
            with self.assertRaises(ValueError):
                upscale_images(patcher, _FakeVAE(latent_size=16), img, upscale_factor=3)

    def test_tiling_math_and_overlap_zero_no_black_seams(self):
        self.assertEqual(tile_positions(100, 256, 192), [0])
        self.assertEqual(tile_positions(256, 256, 192), [0])
        self.assertEqual(tile_positions(500, 256, 192), [0, 192, 244])
        self.assertEqual(even_tile_grid(100, 128, 16), ([0], 100))
        for length in range(129, 700, 7):
            for max_tile, overlap in ((96, 12), (128, 16), (256, 16)):
                starts, tile = even_tile_grid(length, max_tile, overlap)
                self.assertLessEqual(tile, max_tile)
                self.assertEqual((starts[0], starts[-1] + tile), (0, length))
                self.assertTrue(all(overlap <= a + tile - b < tile for a, b in zip(starts, starts[1:])))
                self.assertLessEqual(len(starts), len(tile_positions(length, max_tile, max_tile - overlap)))
        img = torch.randn(1, 3, 100, 300)
        padded, oh, ow = pad_to_min_tile(img, 256)
        self.assertEqual((oh, ow), (100, 300))
        self.assertEqual(tuple(padded.shape), (1, 3, 256, 300))

        # Regression test for #2: overlap=0.0 must NEVER produce zero-weight black seam rows/cols!
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "zero_pred.safetensors"
            _make_synthetic_folded_bf16_checkpoint(ckpt, baked_latent_size=16)
            patcher = load_model(ckpt, compute_dtype=torch.bfloat16)
            # Zero out out_layer so Euler step preserves the uniform white latent exactly.
            with torch.no_grad():
                patcher.model.diffusion_model.out_layer.out_layer.weight.zero_()
                patcher.model.diffusion_model.out_layer.out_layer.bias.zero_()

            # baked_latent_size=16 -> tile_size=128 -> at 4x lq_tile=32; 96x96 input gives 3x3 touching tiles!
            white = torch.ones(1, 96, 96, 3, dtype=torch.float32)
            for mode in ("fast_pixel_blend", "fast_latent_blend"):
                vae = _FakeVAE(latent_size=16)
                out = upscale_images(
                    patcher, vae, white, upscale_factor=4, creativity=4,
                    overlap=0.0, tile_batch_size=1, vae_decode_mode=mode,
                )
                self.assertEqual(tuple(out.shape), (1, 384, 384, 3))
                self.assertGreater(float(out.min().item()), 0.99, f"Black seam detected at overlap=0 in {mode}!")

    def test_validation_guards_header_model_vae_and_ksampler(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # #19: Header-first rejection of non-Kandinsky checkpoint
            bad_ckpt = tmp / "not_kandinsky.safetensors"
            save_file({"some.other.weight": torch.zeros(4, 4)}, str(bad_ckpt))
            with self.assertRaisesRegex(ValueError, "not a Kandinsky-ImageSR-2.0"):
                load_model(bad_ckpt)

            # #26: Unconverted checkpoint missing time_embed_table fails clearly
            missing_tet = tmp / "missing_time_embed.safetensors"
            save_file(
                {
                    "visual_embeddings.in_layer.weight": torch.zeros(256, 64),
                    "out_layer.out_layer.weight": torch.zeros(64, 256),
                    "visual_transformer_blocks.0.self_attention.query_norm.weight": torch.ones(128),
                    "visual_transformer_blocks.0.xattn_bias_table": torch.zeros(19, 256),
                    "visual_transformer_blocks.0.feed_forward.in_layer.weight": torch.zeros(512, 256),
                    "visual_transformer_blocks.0.visual_modulation.out_layer.weight": torch.zeros(9 * 256, 64),
                },
                str(missing_tet),
            )
            with self.assertRaisesRegex(ValueError, "time_embed_table"):
                load_model(missing_tet)

            # Valid checkpoint
            ckpt = tmp / "valid.safetensors"
            _make_synthetic_folded_bf16_checkpoint(ckpt, baked_latent_size=16)
            patcher = load_model(ckpt, compute_dtype=torch.bfloat16)

            # #21: Wiring MODEL to KSampler raises a clear error
            with self.assertRaisesRegex(RuntimeError, "Kandinsky ImageSR 2.0 Upscale"):
                patcher.model.apply_model(torch.zeros(1, 16, 16, 16), torch.tensor([0.244]))

            # #16: memory_required stays realistic even without flash attention
            mem = patcher.model.memory_required([1, 16, 128, 128])
            self.assertLessEqual(mem, 512 << 20)
            self.assertGreaterEqual(mem, 128 << 20)

            # #3: Wrong MODEL rejected
            class _WrongPatcher:
                class model:
                    diffusion_model = nn.Linear(4, 4)

            img = torch.rand(1, 32, 32, 3)
            with self.assertRaises(TypeError):
                upscale_images(_WrongPatcher(), _FakeVAE(), img)

            # #3: Wrong VAEs rejected (SDXL 4-ch, FLUX.2 BN, SD3 learned post_quant_conv)
            sdxl_vae = _FakeVAE()
            sdxl_vae.latent_channels = 4
            with self.assertRaisesRegex(ValueError, "16-channel"):
                upscale_images(patcher, sdxl_vae, img)

            class _SD3VAE(_FakeVAE):
                class first_stage_model:
                    bn = None
                    post_quant_conv = nn.Conv2d(16, 16, 1)

            with self.assertRaisesRegex(ValueError, "post_quant_conv"):
                upscale_images(patcher, _SD3VAE(), img)

            class _Flux2VAE(_FakeVAE):
                class first_stage_model:
                    bn = nn.BatchNorm2d(16)
                    post_quant_conv = nn.Identity()

            with self.assertRaisesRegex(ValueError, "FLUX.2"):
                upscale_images(patcher, _Flux2VAE(), img)

    def test_upscale_nodes_take_image_first_for_bypass(self):
        # ComfyUI feeds any-type ("*") consumers of a bypassed node from input slot 0.
        for node in (KandinskyImageSR2Upscale, KandinskyImageSR2MaskedDualUpscale):
            with self.subTest(node=node.__name__):
                self.assertEqual(node.define_schema().inputs[0].get_io_type(), "IMAGE")

    def test_batch_wide_three_stage_loads_dit_once(self):
        # Regression test for #11: batch of 2 images must only load the DiT once across Stage 2.
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "batch.safetensors"
            _make_synthetic_folded_bf16_checkpoint(ckpt, baked_latent_size=16)
            patcher = load_model(ckpt, compute_dtype=torch.bfloat16)
            vae = _FakeVAE(latent_size=16)
            img_batch = torch.rand(2, 47, 39, 3, dtype=torch.float32)

            dit_load_calls = 0
            orig_load = comfy.model_management.load_models_gpu

            def _counting_load(models, *args, **kwargs):
                nonlocal dit_load_calls
                if patcher in models:
                    dit_load_calls += 1
                return orig_load(models, *args, **kwargs)

            with patch.object(comfy.model_management, "load_models_gpu", side_effect=_counting_load):
                out = upscale_images(
                    patcher, vae, img_batch, upscale_factor=4, creativity=4,
                    overlap=0.25, tile_batch_size=2, vae_decode_mode="fast_pixel_blend",
                )
            self.assertEqual(tuple(out.shape), (2, 188, 156, 3))
            self.assertEqual(dit_load_calls, 1, "DiT should be loaded once per batch, not once per image!")

    def test_accelerated_vae_never_mutates_weights_and_retries_fp16_nan(self):
        # Regression test for #1, #8, #23, #41: accelerated CUDA shallow view leaves FP32 & BF16 weights bit-exact!
        if not (USE_CUDA and torch.cuda.is_available()):
            self.skipTest("Accelerated CUDA VAE path requires --cuda")

        dev = torch.device("cuda:0")
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "accel_vae.safetensors"
            _make_synthetic_folded_bf16_checkpoint(ckpt, baked_latent_size=16)
            patcher = load_model(ckpt, compute_dtype=torch.bfloat16)

            for weight_dtype in (torch.float32, torch.bfloat16):
                for mode in VAE_DECODE_MODES:
                    vae = _FakeAcceleratedVAE(dev, weight_dtype=weight_dtype, inject_fp16_nan_once=(mode == "fast_pixel_blend"))
                    orig_enc_w = vae.first_stage_model.encoder.conv_in.weight.detach().clone()
                    orig_enc_b = vae.first_stage_model.encoder.conv_in.bias.detach().clone()
                    orig_dec_w = vae.first_stage_model.decoder.conv_in.weight.detach().clone()
                    orig_dec_b = vae.first_stage_model.decoder.conv_in.bias.detach().clone()

                    img = torch.rand(1, 47, 39, 3, dtype=torch.float32)
                    with torch.inference_mode():
                        out = upscale_images(
                            patcher, vae, img, upscale_factor=4, creativity=4,
                            overlap=0.25, tile_batch_size=2, vae_decode_mode=mode,
                        )
                    self.assertEqual(tuple(out.shape), (1, 188, 156, 3))
                    self.assertTrue(torch.isfinite(out).all(), f"Non-finite output in mode={mode}")

                    # Shared VAE weights and attributes must be 100% bit-for-bit untouched!
                    self.assertEqual(vae.first_stage_model.encoder.conv_in.weight.dtype, weight_dtype)
                    self.assertEqual(vae.first_stage_model.decoder.conv_in.weight.dtype, weight_dtype)
                    self.assertTrue(torch.equal(vae.first_stage_model.encoder.conv_in.weight, orig_enc_w))
                    self.assertTrue(torch.equal(vae.first_stage_model.encoder.conv_in.bias, orig_enc_b))
                    self.assertTrue(torch.equal(vae.first_stage_model.decoder.conv_in.weight, orig_dec_w))
                    self.assertTrue(torch.equal(vae.first_stage_model.decoder.conv_in.bias, orig_dec_b))
                    self.assertFalse(vae.first_stage_model.decoder.fused_norm)
                    self.assertFalse(vae.first_stage_model.decoder.conv_in.comfy_cast_weights)
                    self.assertFalse(vae.first_stage_model.encoder.conv_in.comfy_cast_weights)
                    self.assertNotIn("comfy_cast_weights", vae.first_stage_model.decoder.conv_in.__dict__)
                    self.assertNotIn("comfy_cast_weights", vae.first_stage_model.encoder.conv_in.__dict__)
                    # Exact module identity must be preserved so aimdo VBAR _pins never duplicate HostBuffer!
                    self.assertTrue(all(cid == id(vae.first_stage_model.encoder.conv_in) for cid in vae.first_stage_model.encoder.seen_conv_ids))
                    self.assertTrue(all(cid == id(vae.first_stage_model.decoder.conv_in) for cid in vae.first_stage_model.decoder.seen_conv_ids))

                    enc_seen = vae.first_stage_model.encoder.encode_dtypes_seen
                    if _has_kitchen_vae_ops() and _supports_kitchen_fp16_conv3d(dev):
                        self.assertEqual(enc_seen[0], torch.float16)
                        self.assertEqual(torch.bfloat16 in enc_seen, mode == "fast_pixel_blend")
                    else:
                        self.assertNotIn(torch.float16, enc_seen)

                    if mode == "exact_stock_pixel_blend":
                        self.assertTrue(all(not f for f in vae.first_stage_model.decoder.fused_flags_seen))
                    if mode == "fast_pixel_blend":
                        self.assertTrue(bool(vae.first_stage_model.decoder.nan_events))
                        self.assertIn(torch.bfloat16, vae.first_stage_model.decoder.decode_dtypes_seen)

    def test_fp16_encoder_attention_matches_full_attention(self):
        if not (USE_CUDA and torch.cuda.is_available() and _supports_kitchen_fp16_conv3d(torch.device("cuda:0"))):
            self.skipTest("FP16 encoder attention requires --cuda on SM80+")
        torch.manual_seed(0)
        # 1536 tokens: one full row slice plus a partial one.
        q, k, v = (torch.randn(2, 512, 32, 48, device="cuda") for _ in range(3))
        flat = [t.flatten(2).transpose(1, 2)[:, None] for t in (q, k, v)]
        want = F.scaled_dot_product_attention(*flat)[:, 0].transpose(1, 2).reshape(q.shape)
        got = _fp16_encoder_attention(q.half(), k.half(), v.half()).float()
        self.assertLess(((got - want).norm() / want.norm()).item(), 1e-2)

    def test_decode_tile_grid_covers_image_within_budget(self):
        dev = torch.device("cuda:0")
        for free_mb, fused, budget, overlap in (
            (900, True, 96 * 96, 12),
            (1300, False, 96 * 96, 12),
            (1300, True, 112 * 128, 12),
            (4000, True, 128 * 128, 16),
            (8000, False, 192 * 192, 16),
            (16000, True, 256 * 256, 16),
        ):
            with patch("comfy.model_management.get_free_memory", return_value=free_mb << 20):
                for h_lat in (62, 97, 115, 192, 300, 512, 1024):
                    for w_lat in (62, 96, 128, 256, 333, 1024):
                        ys, tile_h, xs, tile_w = _decode_tile_grid(dev, h_lat, w_lat, fused)
                        self.assertLessEqual(tile_h * tile_w, budget)
                        for starts, tile, length in ((ys, tile_h, h_lat), (xs, tile_w, w_lat)):
                            self.assertEqual((starts[0], starts[-1] + tile), (0, length))
                            self.assertTrue(all(overlap <= a + tile - b < tile for a, b in zip(starts, starts[1:])))
                        side = math.isqrt(budget)
                        old_h, old_w = even_tile_grid(h_lat, side, overlap), even_tile_grid(w_lat, side, overlap)
                        self.assertLessEqual(
                            len(ys) * tile_h * len(xs) * tile_w, len(old_h[0]) * old_h[1] * len(old_w[0]) * old_w[1]
                        )

    def test_fp16_conv3d_gated_on_sm80_and_clears_fp16_acc_below_sm80(self):
        # Regression test: comfy_kitchen.fp16_conv3d requires SM80+; pre-Ampere (< sm_80) must
        # not enable it and must force allow_fp16_accumulation=False even if launched with --fast fp16_accumulation.
        self.assertFalse(_supports_kitchen_fp16_conv3d(torch.device("cpu")))
        cuda_dev = torch.device("cuda:0")
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            self.assertFalse(_supports_kitchen_fp16_conv3d(cuda_dev))
        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            self.assertTrue(_supports_kitchen_fp16_conv3d(cuda_dev))
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)):
            self.assertTrue(_supports_kitchen_fp16_conv3d(cuda_dev))

        class _MinimalVAE:
            def __init__(self, device: torch.device, vae_dtype: torch.dtype):
                self.device = device
                self.vae_dtype = vae_dtype
                dec = _FakeAcceleratedDecoder(torch.float32)
                self.first_stage_model = type("_FSM", (), {"decoder": dec, "post_quant_conv": None})()

        has_fp16_acc = hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
        orig_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        try:
            # Pre-Ampere (Turing sm_75) with --fast fp16_accumulation already enabled and FP16 VAE.
            if has_fp16_acc:
                torch.backends.cuda.matmul.allow_fp16_accumulation = True
            vae_fp16 = _MinimalVAE(cuda_dev, torch.float16)
            with (
                patch("kandinsky_sr2.tiling._has_kitchen_vae_ops", return_value=True),
                patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            ):
                with _decoder_view_context(vae_fp16, use_fused_norm=True, use_fp16_conv=True) as (fsm, target_dtype):
                    self.assertEqual(target_dtype, torch.float16)
                    self.assertTrue(fsm.decoder.fused_norm)
                    if has_fp16_acc:
                        self.assertFalse(torch.backends.cuda.matmul.allow_fp16_accumulation)
            if has_fp16_acc:
                self.assertTrue(torch.backends.cuda.matmul.allow_fp16_accumulation)

            # Pre-Ampere (sm_75) with FP32 VAE and no BF16 support falls back to FP32 unfused.
            vae_fp32 = _MinimalVAE(cuda_dev, torch.float32)
            with (
                patch("kandinsky_sr2.tiling._has_kitchen_vae_ops", return_value=True),
                patch("torch.cuda.get_device_capability", return_value=(7, 5)),
                patch("comfy.model_management.should_use_bf16", return_value=False),
            ):
                with _decoder_view_context(vae_fp32, use_fused_norm=True, use_fp16_conv=True) as (fsm, target_dtype):
                    self.assertEqual(target_dtype, torch.float32)
                    self.assertFalse(fsm.decoder.fused_norm)
                    if has_fp16_acc:
                        self.assertFalse(torch.backends.cuda.matmul.allow_fp16_accumulation)
            if has_fp16_acc:
                self.assertTrue(torch.backends.cuda.matmul.allow_fp16_accumulation)

            # Ampere+ (sm_86) enables fp16_conv3d path and restores allow_fp16_accumulation on exit.
            if has_fp16_acc:
                torch.backends.cuda.matmul.allow_fp16_accumulation = False
            vae_bf16 = _MinimalVAE(cuda_dev, torch.bfloat16)
            with (
                patch("kandinsky_sr2.tiling._has_kitchen_vae_ops", return_value=True),
                patch("torch.cuda.get_device_capability", return_value=(8, 6)),
            ):
                with _decoder_view_context(vae_bf16, use_fused_norm=True, use_fp16_conv=True) as (fsm, target_dtype):
                    self.assertEqual(target_dtype, torch.float16)
                    self.assertTrue(fsm.decoder.fused_norm)
                    if has_fp16_acc:
                        self.assertTrue(torch.backends.cuda.matmul.allow_fp16_accumulation)
            if has_fp16_acc:
                self.assertFalse(torch.backends.cuda.matmul.allow_fp16_accumulation)
        finally:
            if has_fp16_acc:
                torch.backends.cuda.matmul.allow_fp16_accumulation = orig_acc

    def test_rope_cpu_gpu_bit_identical_and_triton_adaln_parity(self):
        rope_cpu = build_rope_3d(1, 8, 8, axes_dims=(32, 48, 48), device=torch.device("cpu"))
        if _HAS_DIFFUSERS:
            diff_rope = Kandinsky5RoPE3D((32, 48, 48))
            pos = (torch.arange(1), torch.arange(8), torch.arange(8))
            expected = diff_rope((1, 1, 8, 8), pos, (1.0, 1.0, 1.0)).flatten(1, 3)
            self.assertEqual(tuple(rope_cpu.shape), tuple(expected.shape))
            self.assertLess((rope_cpu - expected).abs().max().item(), 1e-6)

        if USE_CUDA and torch.cuda.is_available():
            dev = torch.device("cuda:0")
            # #6: GPU RoPE must match CPU bit-for-bit!
            rope_gpu = build_rope_3d(1, 8, 8, axes_dims=(32, 48, 48), device=dev)
            self.assertTrue(torch.equal(rope_gpu.cpu(), rope_cpu))

            # #14 & #15: Triton fused bias+AdaLN and gated_residual+bias+AdaLN parity vs exact PyTorch
            torch.manual_seed(0)
            x = torch.randn(1, 64, 2560, device=dev, dtype=torch.bfloat16)
            out = torch.randn_like(x)
            gate = torch.randn(2560, device=dev, dtype=torch.float32) * 0.2
            bias = torch.randn(2560, device=dev, dtype=torch.float32) * 0.1
            scale = torch.randn(2560, device=dev, dtype=torch.float32) * 0.1
            shift = torch.randn(2560, device=dev, dtype=torch.float32) * 0.1

            with torch.inference_mode():
                x_ref, y_ref = _add_bias_and_adaln(x.clone(), bias, scale, shift, exact_mode=True)
                x_tri, y_tri = _add_bias_and_adaln(x.clone(), bias, scale, shift, exact_mode=False)
                self.assertTrue(torch.equal(x_tri, x_ref))
                self.assertGreater(F.cosine_similarity(y_ref.float().flatten(), y_tri.float().flatten(), dim=0).item(), 0.99999)

                r_ref, yg_ref = _gated_residual_bias_and_adaln(x.clone(), out, gate, bias, scale, shift, exact_mode=True)
                r_tri, yg_tri = _gated_residual_bias_and_adaln(x.clone(), out, gate, bias, scale, shift, exact_mode=False)
                self.assertTrue(torch.equal(r_tri, r_ref))
                self.assertGreater(F.cosine_similarity(yg_ref.float().flatten(), yg_tri.float().flatten(), dim=0).item(), 0.99999)

    @unittest.skipUnless(_HAS_DIFFUSERS and _HAS_QUANTIZER, "Requires diffusers and comfyui-native-quantizer")
    def test_diffusers_parity_exact_fused_unconverted_and_quantized(self):
        torch.manual_seed(42)
        ref = _ReferenceBakedTransformer(
            model_dim=256,
            ff_dim=512,
            time_dim=64,
            num_visual_blocks=2,
            axes_dims=(32, 48, 48),
            baked_latent_size=16,
        ).eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tf_dir = _export_sharded_reference(ref, tmp)

            unconverted_path = tmp / "unconverted.safetensors"
            unconv_sd = {}
            for shard in sorted(tf_dir.glob("*.safetensors")):
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        unconv_sd[k] = f.get_tensor(k)
            save_file(unconv_sd, str(unconverted_path), metadata={"config": (tf_dir / "config.json").read_text()})

            bf16_path = tmp / "model-bf16.safetensors"
            int8_path = tmp / "model-int8-convrot.safetensors"
            w4a8_path = tmp / "model-w4a8.safetensors"

            shards = sorted(tf_dir.glob("*.safetensors"))
            cfg = json.loads((tf_dir / "config.json").read_text())
            tensors, meta, stats = build_folded_bf16_state_dict(shards, cfg, fuse_qkv=True)
            self.assertLess(stats["mod_fold_max_diff"], 1e-6)
            save_file(tensors, str(bf16_path), metadata=meta)

            dev = "cuda:0" if (USE_CUDA and torch.cuda.is_available()) else "cpu"
            int8_rep = run_quantized_export(
                bf16_path, int8_path, mode="int8_convrot", devices=[dev], mse_scales=True, error_threshold=0.02
            )
            w4a8_rep = run_quantized_export(
                bf16_path, w4a8_path, mode="w4a8", devices=[dev], w4_group_size=16, error_threshold=0.12
            )
            self.assertEqual(int8_rep["quantized_layers"], 8)
            self.assertEqual(w4a8_rep["quantized_layers"], 8)
            self.assertGreater(verify_protected_tensors(bf16_path, int8_path), 0)
            self.assertGreater(verify_protected_tensors(bf16_path, w4a8_path), 0)

            exec_dev = torch.device(dev)
            x_in = torch.randn(1, 16, 16, 16, dtype=torch.bfloat16, device=exec_dev)
            t_idx = 12

            ref_dev = ref.to(device=exec_dev)
            for name, p in ref_dev.named_parameters():
                if not any(tag in name for tag in ("modulation", "time_embed_table", "xattn_bias_table")):
                    p.data = p.data.to(torch.bfloat16)
            with torch.no_grad():
                ref_out = ref_dev(x_in, t_idx).float()

            for label, ckpt_path, exact, min_cos, expect_quant in [
                ("exact_bf16", bf16_path, True, 0.9999, False),
                ("unconverted_auto_fold", unconverted_path, False, 0.999, False),
                ("folded_fused_bf16", bf16_path, False, 0.999, False),
                ("int8_convrot_mse", int8_path, False, 0.99, True),
                ("w4a8_g16", w4a8_path, False, 0.95, True),
            ]:
                patcher = load_model(ckpt_path, compute_dtype=torch.bfloat16, fast_gelu_fusion=False, exact_mode=exact)
                dit = patcher.model.diffusion_model.to(exec_dev)
                if expect_quant:
                    q_count = sum(
                        1
                        for m in dit.modules()
                        if isinstance(m, comfy.ops.MixedPrecisionOp)
                        and isinstance(m.weight, comfy.quant_ops.QuantizedTensor)
                    )
                    self.assertEqual(q_count, 8, f"{label}: expected 8 QuantizedTensor linears")
                    self.assertFalse(isinstance(dit.visual_embeddings.in_layer.weight, comfy.quant_ops.QuantizedTensor))
                    self.assertFalse(isinstance(dit.out_layer.out_layer.weight, comfy.quant_ops.QuantizedTensor))

                t_tensor = torch.tensor([t_idx], device=exec_dev, dtype=torch.long)
                with torch.no_grad():
                    out = dit(x_in, t_tensor).float()
                self.assertTrue(torch.isfinite(out).all(), f"{label}: non-finite output")
                cos = F.cosine_similarity(ref_out.flatten(), out.flatten(), dim=0).item()
                self.assertGreater(cos, min_cos, f"{label}: cosine {cos:.6f} < {min_cos}")

                if label in ("folded_fused_bf16", "int8_convrot_mse"):
                    with torch.no_grad():
                        out_fast = dit(x_in, t_tensor, transformer_options={"fast_gelu_fusion": True}).float()
                    cos_fast = F.cosine_similarity(out.flatten(), out_fast.flatten(), dim=0).item()
                    self.assertGreater(cos_fast, 0.999, f"{label} fast_gelu cosine {cos_fast:.6f}")

    @unittest.skipUnless(_HAS_DIFFUSERS and _HAS_QUANTIZER, "Requires diffusers and comfyui-native-quantizer")
    def test_x1_release_fp32_rebuild_and_upstream_bf16_table(self):
        torch.manual_seed(11)
        ref = _ReferenceBakedTransformer(
            model_dim=256, ff_dim=512, time_dim=64, num_visual_blocks=2, baked_latent_size=16
        ).eval()
        full = {k: v.detach().cpu().contiguous() for k, v in ref.state_dict().items()}
        for k in list(full):
            if not any(tag in k for tag in ("modulation", "time_embed_table", "xattn_bias_table")):
                full[k] = full[k].to(torch.bfloat16)
        legacy_rows = slice(7, None)
        te = full["time_embed_table"]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            # First release: FP32 visual_modulation linears, 19 rows (shared with rows 7..25 of the new one).
            old_dir = tmp / "old"
            old_dir.mkdir()
            old_sd = dict(full)
            old_sd["time_embed_table"] = te[legacy_rows].contiguous()
            for i in range(2):
                k = f"visual_transformer_blocks.{i}.xattn_bias_table"
                old_sd[k] = full[k][legacy_rows].contiguous()
            save_file(old_sd, str(old_dir / "diffusion_pytorch_model.safetensors"))
            (old_dir / "config.json").write_text(json.dumps({"baked_timesteps": list(LEGACY_BAKED_TIMESTEPS)}))

            # Current release: 26 rows, upstream-baked BF16 visual_modulation_table, no block linears.
            new_dir = tmp / "new"
            new_dir.mkdir()
            new_sd = dict(full)
            exact_tables = {}
            for i in range(2):
                pfx = f"visual_transformer_blocks.{i}.visual_modulation.out_layer."
                w, b = new_sd.pop(pfx + "weight"), new_sd.pop(pfx + "bias")
                sa, _, ff = torch.chunk(F.linear(F.silu(te), w, b), 3, dim=-1)
                exact_tables[i] = torch.cat((sa, ff), dim=-1)
                new_sd[f"visual_transformer_blocks.{i}.visual_modulation_table"] = exact_tables[i].to(torch.bfloat16)
            save_file(new_sd, str(new_dir / "diffusion_pytorch_model.safetensors"))
            new_cfg = {"baked_timesteps": list(DEFAULT_BAKED_TIMESTEPS), "baked_latent_size": 16}
            (new_dir / "config.json").write_text(json.dumps(new_cfg))

            new_shards, new_cfg_read = _discover_source_files(new_dir)
            old_shards, old_cfg_read = _discover_source_files(old_dir)
            rebuilt, meta, stats = build_folded_bf16_state_dict(
                new_shards, new_cfg_read, modulation_shards=old_shards, modulation_cfg=old_cfg_read,
                modulation_source_ref="old",
            )
            self.assertEqual(stats["modulation_precision"], "fp32")
            self.assertEqual(stats["modulation_rows_matched"], len(LEGACY_BAKED_TIMESTEPS))
            self.assertLess(stats["upstream_table_rel_l2_max"], 0.01)
            self.assertEqual(meta["modulation_source"], "old")
            for i in range(2):
                table = rebuilt[f"visual_transformer_blocks.{i}.modulation_table"]
                self.assertEqual(table.dtype, torch.float32)
                self.assertEqual(tuple(table.shape), (26, 6, 256))
                self.assertTrue(torch.equal(table.reshape(26, -1), exact_tables[i]))
                self.assertNotIn(f"visual_transformer_blocks.{i}.visual_modulation_table", rebuilt)
            self.assertEqual(json.loads(meta["kandinsky_imagesr2_config"])["baked_timesteps"], list(DEFAULT_BAKED_TIMESTEPS))

            upcast, _, up_stats = build_folded_bf16_state_dict(new_shards, new_cfg_read)
            self.assertEqual(up_stats["modulation_precision"], "bf16-upcast")
            self.assertTrue(torch.equal(
                upcast["visual_transformer_blocks.0.modulation_table"].reshape(26, -1),
                exact_tables[0].to(torch.bfloat16).float(),
            ))

            # A modulation source from a different model must be rejected.
            bad_dir = tmp / "bad"
            bad_dir.mkdir()
            bad_sd = dict(old_sd)
            bad_sd["time_embed_table"] = old_sd["time_embed_table"] + 1e-3
            save_file(bad_sd, str(bad_dir / "diffusion_pytorch_model.safetensors"))
            (bad_dir / "config.json").write_text(json.dumps({"baked_timesteps": list(LEGACY_BAKED_TIMESTEPS)}))
            bad_shards, bad_cfg = _discover_source_files(bad_dir)
            with self.assertRaisesRegex(ValueError, "not the same model"):
                build_folded_bf16_state_dict(new_shards, new_cfg_read, modulation_shards=bad_shards, modulation_cfg=bad_cfg)

            # Converted FP32 rebuild and the raw upstream file both match the reference at an x1 timestep.
            rebuilt_path = tmp / "rebuilt.safetensors"
            save_file(rebuilt, str(rebuilt_path), metadata=meta)
            raw_new_path = tmp / "raw_new.safetensors"
            save_file(new_sd, str(raw_new_path), metadata={"config": json.dumps(new_cfg)})

            x_in = torch.randn(1, 16, 16, 16, dtype=torch.bfloat16)
            t_idx = DEFAULT_BAKED_TIMESTEPS.index(0.05)
            for name, prm in ref.named_parameters():
                if not any(tag in name for tag in ("modulation", "time_embed_table", "xattn_bias_table")):
                    prm.data = prm.data.to(torch.bfloat16)
            with torch.no_grad():
                ref_out = ref(x_in, t_idx).float()
            for label, path in (("fp32_rebuild", rebuilt_path), ("raw_upstream_bf16_table", raw_new_path)):
                dit = load_model(path, compute_dtype=torch.bfloat16).model.diffusion_model
                self.assertEqual(dit.baked_timesteps, DEFAULT_BAKED_TIMESTEPS, label)
                with torch.no_grad():
                    out = dit(x_in, torch.tensor([t_idx], dtype=torch.long)).float()
                cos = F.cosine_similarity(ref_out.flatten(), out.flatten(), dim=0).item()
                self.assertGreater(cos, 0.999, f"{label}: cosine {cos:.6f}")

    def test_flash_neighborhood_attention_matches_brute_force(self):
        torch.manual_seed(3)
        for height, width, window in ((18, 19, 5), (9, 40, 31), (33, 34, 31)):
            q, k, v = torch.randn(3, 2, height * width, 2, 8).unbind(0)
            out = neighborhood_attention(q, k, v, (height, width), window).view(2, height, width, 16)
            size = neighborhood_window_size(height, width, window)
            qg, kg, vg = (t.view(2, height, width, 2, 8) for t in (q, k, v))
            for i, j in ((0, 0), (height - 1, width - 1), (height // 2, 1), (1, width // 2), (height - 2, width - 3)):
                a = max(0, min(i - size // 2, height - size))
                b = max(0, min(j - size // 2, width - size))
                keys, values = (
                    t[:, a : a + size, b : b + size].reshape(2, -1, 2, 8).transpose(1, 2) for t in (kg, vg)
                )
                expected = F.scaled_dot_product_attention(qg[:, i, j].unsqueeze(2), keys, values)
                torch.testing.assert_close(out[:, i, j], expected.squeeze(2).reshape(2, 16))

    def test_flash_triton_neighborhood_kernel_matches_masked_path(self):
        if not (USE_CUDA and sr2_model._TRITON_RUNTIME_OK):
            self.skipTest("Fused neighborhood kernel requires --cuda and Triton")
        torch.manual_seed(4)
        with torch.inference_mode():
            for height, width, heads, head_dim, dtype in (
                (40, 37, 3, 128, torch.bfloat16),  # partial query and key patches on both axes
                (17, 70, 2, 64, torch.float16),  # grid shorter than the window: window shrinks to 17
                (31, 33, 2, 128, torch.float16),
            ):
                qkv = torch.randn(2, height * width, 3, heads, head_dim, device="cuda", dtype=dtype)
                q, k, v = qkv.unbind(2)  # strided views, as the fused QKV projection yields
                self.assertTrue(sr2_model._can_use_triton_neighborhood(q, k, v, None, None))
                fused = neighborhood_attention(q, k, v, (height, width), 31)
                masked = neighborhood_attention(q.float(), k.float(), v.float(), (height, width), 31, exact_mode=True)
                torch.testing.assert_close(fused.float(), masked, atol=2e-2, rtol=2e-2)
                rel = (fused.float() - masked).norm() / masked.norm()
                self.assertLess(rel.item(), 5e-3)
            q32 = q.float()
            self.assertFalse(sr2_model._can_use_triton_neighborhood(q32, q32, q32, None, None))
            self.assertFalse(
                sr2_model._can_use_triton_neighborhood(q, k, v, {"optimized_attention_override": object()}, None)
            )

    def test_flash_checkpoint_loads_folds_and_upscales_whole_image(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "flash.safetensors"
            layout = _make_synthetic_upstream_flash_checkpoint(ckpt)
            patcher = load_model(ckpt, compute_dtype=torch.bfloat16)
            dit = patcher.model.diffusion_model
            self.assertEqual(dit.flash_layout, tuple(tuple(entry) for entry in layout))
            block0 = dit.visual_transformer_blocks[0]
            self.assertEqual(block0.modulation_table.dtype, torch.float32)
            self.assertEqual(tuple(block0.modulation_table.shape), (len(DEFAULT_BAKED_TIMESTEPS), 6, 256))
            self.assertEqual(dit.bridge_bias.dtype, torch.float32)
            self.assertEqual(dit.visual_transformer_blocks[1].self_attention.num_heads, 2)

            bridge_calls = []
            dit.bridge.register_forward_hook(lambda *_: bridge_calls.append(1))
            vae = _FakeVAE()
            img = torch.rand(1, 47, 39, 3)
            out = upscale_images(patcher, vae, img, upscale_factor=2, creativity=4, overlap=0.25)
            self.assertEqual(tuple(out.shape), (1, 94, 78, 3))
            self.assertTrue(bool(torch.isfinite(out).all()))
            self.assertEqual(len(bridge_calls), 1, "bridge must run once per DiT forward")
            self.assertEqual(vae.encode_calls, 1, "a sub-1024 px image is encoded as one shared latent")

            with self.assertRaisesRegex(ValueError, "Flash runs one shared latent"):
                upscale_images_masked_dual(patcher, vae, img, upscale_factor=2)

            bare = Path(tmpdir) / "flash_bf16_no_metadata.safetensors"
            _make_synthetic_upstream_flash_checkpoint(bare, with_metadata=False)
            bare_patcher = load_model(bare, compute_dtype=torch.bfloat16)
            self.assertEqual(bare_patcher.model.diffusion_model.flash_layout, dit.flash_layout)
            bare_out = upscale_images(bare_patcher, _FakeVAE(), img, upscale_factor=2, creativity=4, overlap=0.25)
            torch.testing.assert_close(bare_out, out)

            bad = Path(tmpdir) / "bad_layout.safetensors"
            _make_synthetic_upstream_flash_checkpoint(bad, layout_metadata=[[1, 256]] * 47)
            with self.assertRaisesRegex(ValueError, "flash_layout metadata"):
                load_model(bad, compute_dtype=torch.bfloat16)

    def test_flash_chunked_feed_forward_matches_full(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = Path(tmpdir) / "flash.safetensors"
            _make_synthetic_upstream_flash_checkpoint(ckpt)
            dit = load_model(ckpt, compute_dtype=torch.float32).model.diffusion_model
            block = dit.visual_transformer_blocks[FLASH_BRIDGE_INDEX]
            torch.manual_seed(5)
            ff_in = torch.randn(1, 250, 256)
            residual = torch.randn(1, 250, 256)
            gate = torch.randn(256)
            full = block.feed_forward(ff_in, residual=residual.clone(), residual_scale=gate)
            with patch.object(sr2_model, "FF_TOKEN_CHUNK", 64):
                chunked = block._feed_forward(ff_in, residual.clone(), gate, fast_gelu=False, exact_mode=True)
            torch.testing.assert_close(chunked, full)

    def test_kaggle_notebook_sync_hygiene_and_licenses(self):
        # #45: MIT license file must be shipped alongside Apache-2.0.
        self.assertTrue((ROOT / "licenses" / "MIT-kandinsky-image-sr.txt").is_file())
        self.assertTrue((ROOT / "licenses" / "Apache-2.0.txt").is_file())

        nb_path = ROOT / "notebooks" / "kaggle_quantize_and_upload.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 8)
        full_text = nb_path.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"/(home|Users)/[A-Za-z0-9._-]+/", full_text))
        self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{20,}\b", full_text))

        # #34 & #36: Verify pinned QUANTIZER_REV and byte-identical embedded scripts/quantize.py
        cell2_src = "".join(nb["cells"][2]["source"])
        self.assertRegex(cell2_src, r'''QUANTIZER_REV\s*=\s*["'][0-9a-f]{40}["']''')
        expected_q = (ROOT / "scripts" / "quantize.py").read_text(encoding="utf-8")
        self.assertIn(repr(expected_q), cell2_src, "Notebook embedded quantize.py drifted from scripts/quantize.py!")

        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
