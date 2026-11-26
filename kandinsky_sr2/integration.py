"""Explicit native ComfyUI loader for Kandinsky-ImageSR-2.0.

Follows the ComfyUI-Fibo2-Native design: zero core edits, zero monkey-patching of
``comfy.model_detection`` or ``comfy.supported_models``. Supports pre-folded
native checkpoints (BF16, INT8 ConvRot, W4A8) as well as raw unconverted
single-file or multi-shard Hugging Face checkpoints (auto-folded on load).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import comfy.latent_formats
import comfy.model_base
import comfy.model_detection
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.supported_models_base
import comfy.utils

from .model import (
    DEFAULT_BAKED_TIMESTEPS,
    KandinskyImageSR2Transformer,
    VAE_SCALING_FACTOR,
)


class KandinskyImageSR2LatentFormat(comfy.latent_formats.LatentFormat):
    """FLUX.1 AutoencoderKL latents scaled by 0.3611 ONLY (no shift_factor)."""

    latent_channels = 16
    scale_factor = VAE_SCALING_FACTOR

    def process_in(self, latent: torch.Tensor) -> torch.Tensor:
        return latent * self.scale_factor

    def process_out(self, latent: torch.Tensor) -> torch.Tensor:
        return latent / self.scale_factor


class KandinskyImageSR2Model(comfy.model_base.BaseModel):
    def __init__(self, model_config, device=None):
        super().__init__(
            model_config,
            comfy.model_base.ModelType.FLOW,
            device=device,
            unet_model=KandinskyImageSR2Transformer,
        )


class KandinskyImageSR2Config(comfy.supported_models_base.BASE):
    unet_extra_config = {}
    latent_format = KandinskyImageSR2LatentFormat
    sampling_settings = {"shift": 1.0}
    supported_inference_dtypes = [torch.bfloat16, torch.float16, torch.float32]
    memory_usage_factor = 1.25


def _strip_prefix(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if any(k.startswith(prefix) for k in sd):
            return comfy.utils.state_dict_prefix_replace(sd, {prefix: ""}, filter_keys=False)
    return sd


def fold_unconverted_modulation_inplace(sd: dict[str, torch.Tensor]) -> bool:
    """Fold raw FP32 visual_modulation + out_layer.modulation into exact 19-entry tables.

    Saves ~2.31 GB RAM/VRAM with 0% mathematical loss when loading unconverted
    HF or single-file checkpoints. Returns True if folding was performed.
    """
    if "visual_transformer_blocks.0.modulation_table" in sd:
        return False
    if "time_embed_table" not in sd:
        return False

    time_embed_table = sd.pop("time_embed_table").float()
    activated = F.silu(time_embed_table)
    num_blocks = comfy.model_detection.count_blocks(sd.keys(), "visual_transformer_blocks.{}.")

    for i in range(num_blocks):
        w_key = f"visual_transformer_blocks.{i}.visual_modulation.out_layer.weight"
        b_key = f"visual_transformer_blocks.{i}.visual_modulation.out_layer.bias"
        if w_key not in sd:
            raise ValueError(f"Unconverted checkpoint missing {w_key}")
        w = sd.pop(w_key).float()
        b = sd.pop(b_key).float() if b_key in sd else None
        full = F.linear(activated, w, b)  # [T, 9 * model_dim]
        self_attn_params, _unused_cross, ff_params = torch.chunk(full, 3, dim=-1)
        model_dim = self_attn_params.shape[-1] // 3
        table = torch.cat((self_attn_params, ff_params), dim=-1).view(-1, 6, model_dim)
        sd[f"visual_transformer_blocks.{i}.modulation_table"] = table.contiguous()
        del w, b, full, self_attn_params, _unused_cross, ff_params

    out_w_key = "out_layer.modulation.out_layer.weight"
    out_b_key = "out_layer.modulation.out_layer.bias"
    if out_w_key in sd:
        w = sd.pop(out_w_key).float()
        b = sd.pop(out_b_key).float() if out_b_key in sd else None
        out_mod = F.linear(activated, w, b)  # [T, 2 * model_dim]
        model_dim = out_mod.shape[-1] // 2
        sd["out_layer.modulation_table"] = out_mod.view(-1, 2, model_dim).contiguous()
        del w, b, out_mod

    return True


def _extract_quant_config(sd: dict[str, torch.Tensor], metadata: dict[str, str] | None) -> dict[str, Any]:
    quant_config: dict[str, Any] = {}
    if metadata and "_quantization_metadata" in metadata:
        try:
            raw = json.loads(metadata["_quantization_metadata"])
            if isinstance(raw, dict):
                quant_config = raw
        except json.JSONDecodeError:
            logging.warning("KandinskyImageSR2: ignoring malformed _quantization_metadata")
    if not quant_config and any(k.endswith(".comfy_quant") for k in sd):
        # MixedPrecisionOps reads per-layer `.comfy_quant` tensors directly when quant_config is truthy.
        quant_config = {"format_version": "1.0", "layers": {}}
    return quant_config


def infer_model_config(
    sd: dict[str, torch.Tensor],
    metadata: dict[str, str] | None = None,
    fast_gelu_fusion: bool = False,
) -> dict[str, Any]:
    """Infer architecture hyperparameters safely from header metadata and tensor shapes."""
    required = (
        "visual_embeddings.in_layer.weight",
        "out_layer.out_layer.weight",
        "visual_transformer_blocks.0.self_attention.query_norm.weight",
        "visual_transformer_blocks.0.xattn_bias_table",
        "visual_transformer_blocks.0.feed_forward.in_layer.weight",
    )
    missing = [k for k in required if k not in sd]
    if missing:
        raise ValueError(
            f"Not a Kandinsky-ImageSR-2.0 baked checkpoint; missing required keys: {missing}"
        )

    header_cfg: dict[str, Any] = {}
    if metadata:
        for key in ("kandinsky_imagesr2_config", "config"):
            if key in metadata:
                try:
                    parsed = json.loads(metadata[key])
                    if isinstance(parsed, dict):
                        header_cfg = parsed
                        break
                except json.JSONDecodeError:
                    pass

    # Inspect only dim 0 of linear weights so packed 4-bit/6-bit dim 1 never misleads detection.
    model_dim = int(sd["visual_embeddings.in_layer.weight"].shape[0])
    ff_dim = int(sd["visual_transformer_blocks.0.feed_forward.in_layer.weight"].shape[0])
    head_dim = int(sd["visual_transformer_blocks.0.self_attention.query_norm.weight"].shape[0])
    num_visual_blocks = comfy.model_detection.count_blocks(
        sd.keys(), "visual_transformer_blocks.{}."
    )
    fused_qkv = "visual_transformer_blocks.0.self_attention.to_qkv.weight" in sd
    if not fused_qkv and "visual_transformer_blocks.0.self_attention.to_query.weight" not in sd:
        raise ValueError("Checkpoint missing both to_qkv.weight and to_query.weight in block 0")

    patch_size = tuple(int(v) for v in header_cfg.get("patch_size", (1, 2, 2)))
    out_visual_dim = int(sd["out_layer.out_layer.weight"].shape[0]) // (
        patch_size[0] * patch_size[1] * patch_size[2]
    )
    in_visual_dim = int(header_cfg.get("in_visual_dim", out_visual_dim))

    if "axes_dims" in header_cfg and sum(header_cfg["axes_dims"]) == head_dim:
        axes_dims = tuple(int(v) for v in header_cfg["axes_dims"])
    elif head_dim == 128:
        axes_dims = (32, 48, 48)
    elif head_dim == 64:
        axes_dims = (16, 24, 24)
    else:
        raise ValueError(f"Unsupported head_dim={head_dim} without axes_dims in checkpoint metadata")

    num_timesteps = int(sd["visual_transformer_blocks.0.xattn_bias_table"].shape[0])
    baked_timesteps = tuple(
        float(v) for v in header_cfg.get("baked_timesteps", DEFAULT_BAKED_TIMESTEPS)
    )
    if len(baked_timesteps) != num_timesteps:
        raise ValueError(
            f"baked_timesteps count ({len(baked_timesteps)}) does not match "
            f"xattn_bias_table rows ({num_timesteps})"
        )

    return {
        "in_visual_dim": in_visual_dim,
        "out_visual_dim": out_visual_dim,
        "patch_size": patch_size,
        "model_dim": model_dim,
        "ff_dim": ff_dim,
        "num_visual_blocks": num_visual_blocks,
        "axes_dims": axes_dims,
        "baked_timesteps": baked_timesteps,
        "baked_latent_size": int(header_cfg.get("baked_latent_size", 128)),
        "scale_factor": tuple(float(v) for v in header_cfg.get("scale_factor", (1.0, 1.0, 1.0))),
        "fused_qkv": fused_qkv,
        "fast_gelu_fusion": bool(fast_gelu_fusion),
    }


def load_model(
    path: str | Path,
    compute_dtype: torch.dtype = torch.bfloat16,
    fast_gelu_fusion: bool = False,
) -> comfy.model_patcher.CoreModelPatcher:
    """Load a Kandinsky-ImageSR-2.0 checkpoint into a native ComfyUI CoreModelPatcher."""
    sd, metadata = comfy.utils.load_torch_file(str(path), return_metadata=True)
    sd = _strip_prefix(sd)
    fast_disk = comfy.storage.state_dict_fast_disk(sd)

    folded_on_load = fold_unconverted_modulation_inplace(sd)
    if folded_on_load:
        logging.info(
            "KandinskyImageSR2: folded raw FP32 visual_modulation into compact exact tables on load"
        )
        # Newly materialized modulation_table tensors live in host RAM, not on fast_disk.
        fast_disk = False

    unet_config = infer_model_config(sd, metadata=metadata, fast_gelu_fusion=fast_gelu_fusion)
    quant_config = _extract_quant_config(sd, metadata)

    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()

    cfg = KandinskyImageSR2Config(unet_config)
    cfg.set_inference_dtype(compute_dtype, None)
    if quant_config:
        cfg.quant_config = quant_config
        disabled = comfy.ops.get_disabled_quant_formats(load_device)
        cfg.custom_operations = comfy.ops.mixed_precision_ops(
            quant_config, compute_dtype=compute_dtype, disabled=disabled
        )
    else:
        cfg.custom_operations = comfy.ops.manual_cast

    model = KandinskyImageSR2Model(cfg, device=offload_device)
    patcher = comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=load_device,
        offload_device=offload_device,
        fast_disk=fast_disk,
    )
    missing, unexpected = model.diffusion_model.load_state_dict(
        sd, strict=True, assign=patcher.is_dynamic()
    )
    if missing or unexpected:
        raise ValueError(
            f"Unexpected state dict mismatch (missing={missing[:5]}, unexpected={unexpected[:5]})"
        )
    return patcher
