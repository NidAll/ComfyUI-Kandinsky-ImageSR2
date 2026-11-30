"""Resumable, dual-GPU Kandinsky-ImageSR-2.0 converter & quantizer for ComfyUI.

Produces ComfyUI-ready single-file safetensors checkpoints:
  1. BF16 (FP32 modulation-folded, optionally QKV-fused) -- ~7.95 GB (2.3 GB smaller than the first FP32-modulation release)
  2. INT8 ConvRot-256 (per-row FP32 scales + weight-MSE scale search by default) -- ~4.00 GB
  3. W4A8 (asym_w4a8_int8, G=16, ConvRot-256, adaptive Lloyd-Max codebook) -- ~2.28 GB

Since the upstream x1 release (26 baked timesteps, BF16 ``visual_modulation_table``), pass the
first release's FP32 ``visual_modulation`` weights via ``--modulation-source`` to rebuild exact FP32
tables for all 26 timesteps; without it the upstream BF16 table is upcast to FP32.

Designed for both Kaggle 2x T4 (sm_75, 2x16 GB VRAM) parallel conversion and local hosts.
Uses pure PyTorch codecs from ``comfyui-native-quantizer`` (no comfy-kitchen binary required
during conversion). The ComfyUI inference pack never imports this script.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from native_quantizer.codecs.int8 import quantize_int8_tensorwise_weight
from native_quantizer.codecs.rotation import _native_convrot, build_hadamard
from native_quantizer.codecs.w4a8 import (
    assign_grid,
    dequantize_w4a8_weight,
    quantize_w4a8_weight,
)
from native_quantizer.optimization import OptimizationConfig

SOURCE_REPO_DEFAULT = "kandinskylab/Kandinsky-ImageSR-2.0@3dd0e6aefb1e86b2af95f01f0599195d68e610cd"
MODULATION_SOURCE_REF_DEFAULT = "kandinskylab/Kandinsky-ImageSR-2.0@7d5b5ed7def0b45b98f398c0b295a6b1658863db"
RECIPE_VERSION = "kandinsky-imagesr2-native-v2"

# Upstream-baked BF16 tables are rounded copies of the FP32 projection; a layout or source mismatch
# shows up as O(1) relative error, BF16 rounding as O(1e-3).
UPSTREAM_TABLE_REL_L2_LIMIT = 0.02

LEGACY_BAKED_TIMESTEPS = (
    0.07, 0.086, 0.1, 0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207,
    0.21, 0.2255, 0.244, 0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
)
X1_BAKED_TIMESTEPS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05) + LEGACY_BAKED_TIMESTEPS

QUANTIZE_PATTERN = re.compile(
    r"^visual_transformer_blocks\.\d+\."
    r"(self_attention\.(to_qkv|to_query|to_key|to_value|out_layer)|"
    r"feed_forward\.(in_layer|out_layer))\.weight$"
)

PROTECTED_PATTERN = re.compile(
    r"^(visual_embeddings|out_layer|time_embed_table)(\.|$)|"
    r"^visual_transformer_blocks\.\d+\."
    r"(modulation_table|visual_modulation|xattn_bias_table|"
    r"self_attention\.(query_norm|key_norm))(\.|$)"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_devices(spec: str) -> list[str]:
    spec = spec.strip()
    if spec == "auto":
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            return [f"cuda:{i}" for i in range(count)]
        return ["cpu"]
    return [item.strip() for item in spec.split(",") if item.strip()]


def _cuda_supports_fp8_cast(device: str) -> bool:
    if not device.startswith("cuda"):
        return False
    try:
        x = torch.ones((4,), device=device, dtype=torch.float32)
        y = x.to(torch.float8_e4m3fn)
        return y.dtype == torch.float8_e4m3fn and bool(torch.isfinite(y.float()).all())
    except Exception:
        return False


def _discover_source_files(source: Path) -> tuple[list[Path], dict[str, Any]]:
    if source.is_file():
        with safe_open(str(source), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        cfg: dict[str, Any] = {}
        for k in ("kandinsky_imagesr2_config", "config"):
            if k in meta:
                try:
                    cfg = json.loads(meta[k])
                    break
                except json.JSONDecodeError:
                    pass
        return [source], cfg

    shards = sorted(source.glob("diffusion_pytorch_model*.safetensors"))
    if not shards:
        shards = sorted(source.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No safetensors files found in {source}")
    cfg_path = source / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return shards, cfg


def _build_tensor_index(shards: list[Path]) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                index[key] = shard
    return index


def _count_blocks(keys: set[str]) -> int:
    block_ids = set()
    for k in keys:
        if k.startswith("visual_transformer_blocks."):
            parts = k.split(".")
            if len(parts) > 1 and parts[1].isdigit():
                block_ids.add(int(parts[1]))
    return (max(block_ids) + 1) if block_ids else 0


class _ShardReader:
    """Lazy safetensors shard cache so conversion reads tensors on demand without preloading all shards."""

    def __init__(self, shards: list[Path]) -> None:
        self.index = _build_tensor_index(shards)
        self._handles: dict[Path, Any] = {}

    def __enter__(self) -> _ShardReader:
        return self

    def __exit__(self, *args) -> None:
        for handle in self._handles.values():
            handle.__exit__(None, None, None)
        self._handles.clear()

    def get(self, key: str) -> torch.Tensor:
        shard = self.index[key]
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(str(shard), framework="pt", device="cpu")
            handle.__enter__()
            self._handles[shard] = handle
        return handle.get_tensor(key)


def _check_modulation_source_rows(
    time_embed_table: torch.Tensor,
    baked_timesteps: list[float],
    mod_time_embed: torch.Tensor,
    mod_timesteps: list[float],
) -> int:
    """Prove the modulation source is the same model: its time_embed rows must match the main source."""
    if mod_time_embed.shape[-1] != time_embed_table.shape[-1]:
        raise ValueError("Modulation source time_embed_table width does not match the main source")
    if len(mod_timesteps) != mod_time_embed.shape[0]:
        raise ValueError("Modulation source baked_timesteps count does not match its time_embed_table rows")
    matched = 0
    for j, t in enumerate(mod_timesteps):
        hits = [i for i, v in enumerate(baked_timesteps) if abs(v - t) <= 1e-6]
        if not hits:
            continue
        if not torch.equal(time_embed_table[hits[0]], mod_time_embed[j]):
            raise ValueError(
                f"time_embed_table row for t={t} differs between the main and modulation sources; "
                "they are not the same model release"
            )
        matched += 1
    if matched == 0:
        raise ValueError("Modulation source shares no baked timestep with the main source")
    return matched


def build_folded_bf16_state_dict(
    shards: list[Path],
    source_cfg: dict[str, Any],
    *,
    fuse_qkv: bool = True,
    source_ref: str = SOURCE_REPO_DEFAULT,
    modulation_shards: list[Path] | None = None,
    modulation_cfg: dict[str, Any] | None = None,
    modulation_source_ref: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str], dict[str, Any]]:
    """Stream shards lazily, fold visual_modulation -> FP32 modulation_table, optionally fuse QKV.

    Per block the FP32 table comes from, in order: FP32 ``visual_modulation`` linears in the main
    source, the same linears in ``modulation_shards`` (evaluated on the main source's
    ``time_embed_table``), or the main source's upstream BF16 ``visual_modulation_table`` upcast.
    """
    with _ShardReader(shards) as reader, _ShardReader(modulation_shards or []) as mod_reader:
        all_keys = set(reader.index.keys())
        mod_keys = set(mod_reader.index.keys())
        num_blocks = _count_blocks(all_keys)
        if num_blocks == 0:
            raise ValueError("Source checkpoint contains no visual_transformer_blocks.* keys")

        already_folded = "visual_transformer_blocks.0.modulation_table" in all_keys
        already_fused_qkv = "visual_transformer_blocks.0.self_attention.to_qkv.weight" in all_keys

        consumed: set[str] = set()
        out: dict[str, torch.Tensor] = {}
        mod_fold_max_diff = 0.0
        upstream_table_rel_l2_max = None
        modulation_precision = "fp32"
        modulation_rows_matched = None

        num_rows = int(reader.get("visual_transformer_blocks.0.xattn_bias_table").shape[0])
        if "baked_timesteps" in source_cfg:
            baked_timesteps = [float(v) for v in source_cfg["baked_timesteps"]]
        elif num_rows == len(X1_BAKED_TIMESTEPS):
            baked_timesteps = list(X1_BAKED_TIMESTEPS)
        elif num_rows == len(LEGACY_BAKED_TIMESTEPS):
            baked_timesteps = list(LEGACY_BAKED_TIMESTEPS)
        else:
            raise ValueError(f"Cannot infer baked_timesteps for {num_rows} table rows; add config.json")
        if len(baked_timesteps) != num_rows:
            raise ValueError(
                f"baked_timesteps count ({len(baked_timesteps)}) does not match table rows ({num_rows})"
            )

        # 1. Fold modulation tables on the fly (never holds all 2.36 GB of raw FP32 weights at once).
        if not already_folded:
            if "time_embed_table" not in all_keys:
                raise ValueError("Unfolded checkpoint is missing time_embed_table")
            time_embed_table = reader.get("time_embed_table").float()
            consumed.add("time_embed_table")
            activated = F.silu(time_embed_table)

            if mod_keys:
                if "time_embed_table" not in mod_keys:
                    raise ValueError("Modulation source is missing time_embed_table")
                mod_cfg = modulation_cfg or {}
                mod_time_embed = mod_reader.get("time_embed_table").float()
                mod_timesteps = [
                    float(v)
                    for v in mod_cfg.get(
                        "baked_timesteps",
                        LEGACY_BAKED_TIMESTEPS if mod_time_embed.shape[0] == len(LEGACY_BAKED_TIMESTEPS) else (),
                    )
                ]
                modulation_rows_matched = _check_modulation_source_rows(
                    time_embed_table, baked_timesteps, mod_time_embed, mod_timesteps
                )
                del mod_time_embed

            for i in range(num_blocks):
                w_key = f"visual_transformer_blocks.{i}.visual_modulation.out_layer.weight"
                b_key = f"visual_transformer_blocks.{i}.visual_modulation.out_layer.bias"
                table_key = f"visual_transformer_blocks.{i}.visual_modulation_table"
                upstream_table = None
                if table_key in all_keys:
                    upstream_table = reader.get(table_key).float()
                    consumed.add(table_key)

                if w_key in all_keys:
                    w_src = reader
                    consumed.add(w_key)
                elif w_key in mod_keys:
                    w_src = mod_reader
                else:
                    w_src = None

                if w_src is not None:
                    w = w_src.get(w_key).float()
                    b = None
                    if b_key in all_keys or b_key in mod_keys:
                        b = (reader if b_key in all_keys else mod_reader).get(b_key).float()
                        consumed.add(b_key)
                    full = F.linear(activated, w, b)
                    sa_p, _dead_cross, ff_p = torch.chunk(full, 3, dim=-1)
                    model_dim = sa_p.shape[-1] // 3
                    table = torch.cat((sa_p, ff_p), dim=-1).view(-1, 6, model_dim).contiguous()
                    ref0 = F.linear(F.silu(time_embed_table[:1]), w, b)
                    ref_sa, _, ref_ff = torch.chunk(ref0, 3, dim=-1)
                    diff = (
                        table[:1].reshape(1, -1) - torch.cat((ref_sa, ref_ff), dim=-1)
                    ).abs().max().item()
                    mod_fold_max_diff = max(mod_fold_max_diff, diff)
                    del w, b, full, sa_p, _dead_cross, ff_p
                    if upstream_table is not None:
                        rel_l2, _ = _rel_l2_and_cos(upstream_table, table.reshape(upstream_table.shape))
                        upstream_table_rel_l2_max = max(upstream_table_rel_l2_max or 0.0, rel_l2)
                        if rel_l2 > UPSTREAM_TABLE_REL_L2_LIMIT:
                            raise ValueError(
                                f"block {i}: FP32 rebuild disagrees with upstream visual_modulation_table "
                                f"(rel_l2={rel_l2:.4g} > {UPSTREAM_TABLE_REL_L2_LIMIT})"
                            )
                elif upstream_table is not None:
                    if upstream_table.shape[-1] % 6:
                        raise ValueError(f"{table_key} has unexpected shape {tuple(upstream_table.shape)}")
                    table = upstream_table.view(upstream_table.shape[0], 6, -1).contiguous()
                    modulation_precision = "bf16-upcast"
                else:
                    raise ValueError(
                        f"block {i}: no visual_modulation weights or visual_modulation_table in any source"
                    )
                out[f"visual_transformer_blocks.{i}.modulation_table"] = table
                del upstream_table

            out_w_key = "out_layer.modulation.out_layer.weight"
            out_b_key = "out_layer.modulation.out_layer.bias"
            out_src = reader if out_w_key in all_keys else mod_reader
            out_w = out_src.get(out_w_key).float()
            consumed.add(out_w_key)
            out_b = None
            if out_b_key in all_keys or out_b_key in mod_keys:
                out_b = (reader if out_b_key in all_keys else mod_reader).get(out_b_key).float()
                consumed.add(out_b_key)
            out_full = F.linear(activated, out_w, out_b)
            model_dim = out_full.shape[-1] // 2
            out["out_layer.modulation_table"] = out_full.view(-1, 2, model_dim).contiguous()
            del out_w, out_b, out_full, time_embed_table, activated
        else:
            for i in range(num_blocks):
                k = f"visual_transformer_blocks.{i}.modulation_table"
                out[k] = reader.get(k).float().contiguous()
                consumed.add(k)
            out["out_layer.modulation_table"] = reader.get("out_layer.modulation_table").float().contiguous()
            consumed.add("out_layer.modulation_table")

        # 2. Fuse QKV per block if requested and not already fused.
        effective_fused_qkv = already_fused_qkv or fuse_qkv
        if fuse_qkv and not already_fused_qkv:
            for i in range(num_blocks):
                pfx = f"visual_transformer_blocks.{i}.self_attention."
                qk, kk, vk = pfx + "to_query.weight", pfx + "to_key.weight", pfx + "to_value.weight"
                wq, wk, wv = reader.get(qk), reader.get(kk), reader.get(vk)
                consumed.update((qk, kk, vk))
                out[pfx + "to_qkv.weight"] = torch.cat((wq, wk, wv), dim=0).contiguous()
                del wq, wk, wv

                bqk, bkk, bvk = pfx + "to_query.bias", pfx + "to_key.bias", pfx + "to_value.bias"
                if bqk in all_keys:
                    bq, bk, bv = reader.get(bqk), reader.get(bkk), reader.get(bvk)
                    consumed.update((bqk, bkk, bvk))
                    out[pfx + "to_qkv.bias"] = torch.cat((bq, bk, bv), dim=0).contiguous()
                    del bq, bk, bv

        # 3. Copy remaining tensors untouched (preserving exact precision).
        for k in sorted(all_keys - consumed):
            v = reader.get(k)
            if not torch.isfinite(v.float()).all():
                raise ValueError(f"Non-finite values in source tensor {k}")
            out[k] = v.contiguous()

    # Infer / normalize embedded config metadata
    model_dim = int(out["visual_embeddings.in_layer.weight"].shape[0])
    ff_dim = int(out["visual_transformer_blocks.0.feed_forward.in_layer.weight"].shape[0])
    head_dim = int(out["visual_transformer_blocks.0.self_attention.query_norm.weight"].shape[0])
    patch_size = list(source_cfg.get("patch_size", [1, 2, 2]))
    axes_dims = list(source_cfg.get("axes_dims", [32, 48, 48] if head_dim == 128 else [16, 24, 24]))
    out_visual_dim = int(out["out_layer.out_layer.weight"].shape[0]) // (
        patch_size[0] * patch_size[1] * patch_size[2]
    )

    clean_cfg = {
        "in_visual_dim": int(source_cfg.get("in_visual_dim", out_visual_dim)),
        "out_visual_dim": out_visual_dim,
        "patch_size": patch_size,
        "model_dim": model_dim,
        "ff_dim": ff_dim,
        "num_visual_blocks": num_blocks,
        "axes_dims": axes_dims,
        "baked_timesteps": baked_timesteps,
        "baked_latent_size": int(source_cfg.get("baked_latent_size", 128)),
        "scale_factor": list(source_cfg.get("scale_factor", [1.0, 1.0, 1.0])),
        "fused_qkv": effective_fused_qkv,
        "folded_modulation": True,
        "modulation_precision": modulation_precision,
        "vae_scaling_factor": 0.3611,
        "vae_shift_factor": 0.0,
    }
    metadata = {
        "kandinsky_imagesr2_config": json.dumps(clean_cfg, separators=(",", ":")),
        "source": source_ref,
        "license": "MIT",
        "recipe": RECIPE_VERSION,
    }
    if mod_keys and modulation_source_ref:
        metadata["modulation_source"] = modulation_source_ref
    stats = {
        "num_blocks": num_blocks,
        "model_dim": model_dim,
        "ff_dim": ff_dim,
        "fused_qkv": effective_fused_qkv,
        "folded_modulation": True,
        "mod_fold_max_diff": mod_fold_max_diff,
        "modulation_precision": modulation_precision,
        "upstream_table_rel_l2_max": upstream_table_rel_l2_max,
        "modulation_rows_matched": modulation_rows_matched,
        "baked_timesteps": len(baked_timesteps),
        "tensor_count": len(out),
    }
    return out, metadata, stats


def _rel_l2_and_cos(ref: torch.Tensor, restored: torch.Tensor) -> tuple[float, float]:
    r = ref.double().flatten()
    q = restored.double().flatten()
    diff_norm = (q - r).square().sum().sqrt()
    ref_norm = r.square().sum().sqrt().clamp(min=1e-30)
    q_norm = q.square().sum().sqrt().clamp(min=1e-30)
    rel_l2 = float((diff_norm / ref_norm).item())
    cosine = float(((r * q).sum() / (ref_norm * q_norm)).item())
    return rel_l2, cosine


def _quantize_layer_int8_convrot(
    name: str,
    weight_cpu: torch.Tensor,
    device: str,
    *,
    group_size: int = 256,
    mse_config: OptimizationConfig | None = None,
    error_threshold: float = 0.02,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if weight_cpu.shape[1] % group_size != 0:
        raise ValueError(f"{name}: K={weight_cpu.shape[1]} not divisible by {group_size}")
    ctx = torch.cuda.device(device) if device.startswith("cuda") else _nullctx()
    with ctx:
        w = weight_cpu.to(device=device, dtype=torch.float32)
        rotated = _native_convrot(w, group_size)
        q, scale = quantize_int8_tensorwise_weight(rotated, optimization=mse_config)
        restored = _native_convrot(q.float() * scale, group_size)
        if not bool(torch.isfinite(restored).all()):
            raise ValueError(f"Non-finite reconstruction in INT8 ConvRot layer {name}")
        rel_l2, cosine = _rel_l2_and_cos(w, restored)
        if rel_l2 > error_threshold:
            raise ValueError(
                f"INT8 ConvRot reconstruction gate failed for {name}: rel_l2={rel_l2:.6f} > {error_threshold}"
            )
        prefix = name.removesuffix("weight")
        layer_conf = {
            "format": "int8_tensorwise",
            "convrot": True,
            "convrot_groupsize": group_size,
            "full_precision_matrix_mult": False,
        }
        payload = {
            name: q.cpu().contiguous(),
            prefix + "weight_scale": scale.cpu().contiguous(),
            prefix + "comfy_quant": torch.tensor(
                list(json.dumps(layer_conf, separators=(",", ":")).encode("utf-8")),
                dtype=torch.uint8,
            ),
        }
        del w, rotated, q, scale, restored
    record = {
        "name": name,
        "format": "int8_tensorwise",
        "shape": list(weight_cpu.shape),
        "convrot_groupsize": group_size,
        "mse": bool(mse_config and mse_config.enabled),
        "rel_l2": rel_l2,
        "cosine": cosine,
        "device": device,
    }
    return payload, record


def _quantize_layer_w4a8(
    name: str,
    weight_cpu: torch.Tensor,
    device: str,
    *,
    w4_group_size: int = 16,
    convrot_groupsize: int = 256,
    codebook_mode: str = "auto",
    error_threshold: float = 0.12,
    cuda_fp8_cast_ok: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if weight_cpu.shape[1] % convrot_groupsize != 0:
        raise ValueError(f"{name}: K={weight_cpu.shape[1]} not divisible by {convrot_groupsize}")
    ctx = torch.cuda.device(device) if device.startswith("cuda") else _nullctx()
    with ctx:
        w = weight_cpu.to(device=device, dtype=torch.float32)
        if not device.startswith("cuda") or cuda_fp8_cast_ok:
            packed, s_rel, s_channel, correction, codebook = quantize_w4a8_weight(
                w,
                group_size=w4_group_size,
                convrot_groupsize=convrot_groupsize,
                symmetric=True,
                scale_dtype=torch.float8_e4m3fn,
                codebook=True,
                seed=0,
                codebook_mode=codebook_mode,
            )
        else:
            # Turing sm_75 fallback if container PyTorch lacks CUDA float8_e4m3fn cast:
            # symmetric=True with codebook=True always leaves correction=None, so quantizing
            # s_rel to FP8 on CPU and re-assigning the grid on GPU matches the native codec exactly.
            packed_tmp, s_rel_f32, s_channel, correction, codebook = quantize_w4a8_weight(
                w,
                group_size=w4_group_size,
                convrot_groupsize=convrot_groupsize,
                symmetric=True,
                scale_dtype=torch.float32,
                codebook=True,
                seed=0,
                codebook_mode=codebook_mode,
            )
            assert correction is None, "Turing FP8 fallback assumes symmetric W4A8 (correction=None)"
            del packed_tmp
            s_rel_fp8_cpu = s_rel_f32.cpu().to(torch.float8_e4m3fn).contiguous()
            s_rel_grid = s_rel_fp8_cpu.float().to(device=device)
            rotated = _native_convrot(w, convrot_groupsize)
            n, k = rotated.shape
            groups = k // w4_group_size
            grouped_w = rotated.view(n, groups, w4_group_size)
            assert codebook is not None
            levels = (
                (codebook.view(1, 1, 16) * s_rel_grid.unsqueeze(-1))
                .round_()
                .clamp_(-127, 127)
            )
            unsigned = assign_grid(grouped_w, levels, s_channel).view(n, k)
            packed = (
                ((unsigned[:, 0::2] & 0xF) | ((unsigned[:, 1::2] & 0xF) << 4))
                .to(torch.int8)
                .contiguous()
            )
            s_rel = s_rel_fp8_cpu
            del s_rel_f32, s_rel_grid, rotated, grouped_w, levels, unsigned

        s_rel_for_dq = (
            s_rel.float().to(device=device)
            if (device.startswith("cuda") and not cuda_fp8_cast_ok)
            else s_rel
        )
        restored = dequantize_w4a8_weight(
            packed,
            s_rel_for_dq,
            s_channel,
            codebook=codebook,
            correction=correction,
            group_size=w4_group_size,
            convrot_groupsize=convrot_groupsize,
            output_dtype=torch.float32,
        )
        if not bool(torch.isfinite(restored).all()):
            raise ValueError(f"Non-finite reconstruction in W4A8 layer {name}")
        rel_l2, cosine = _rel_l2_and_cos(w, restored)
        if rel_l2 > error_threshold:
            raise ValueError(
                f"W4A8 reconstruction gate failed for {name}: rel_l2={rel_l2:.6f} > {error_threshold}"
            )
        prefix = name.removesuffix("weight")
        layer_conf = {
            "format": "asym_w4a8_int8",
            "group_size": w4_group_size,
            "convrot_groupsize": convrot_groupsize,
            "full_precision_matrix_mult": False,
        }
        payload: dict[str, torch.Tensor] = {
            name: packed.cpu().contiguous(),
            prefix + "weight_s_rel": s_rel.cpu().contiguous(),
            prefix + "weight_s_channel": s_channel.cpu().contiguous(),
            prefix + "comfy_quant": torch.tensor(
                list(json.dumps(layer_conf, separators=(",", ":")).encode("utf-8")),
                dtype=torch.uint8,
            ),
        }
        if codebook is not None:
            payload[prefix + "weight_codebook"] = codebook.cpu().contiguous()
        if correction is not None:
            payload[prefix + "weight_correction"] = correction.cpu().contiguous()
        del w, packed, s_rel, s_channel, correction, codebook, restored
    record = {
        "name": name,
        "format": "asym_w4a8_int8",
        "shape": list(weight_cpu.shape),
        "group_size": w4_group_size,
        "convrot_groupsize": convrot_groupsize,
        "codebook_mode": codebook_mode,
        "rel_l2": rel_l2,
        "cosine": cosine,
        "device": device,
    }
    return payload, record


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _write_atomic_safetensors(
    tensors: dict[str, torch.Tensor],
    output_path: Path,
    metadata: dict[str, str],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, output_path)


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {}
    rel_l2s = sorted(r["rel_l2"] for r in records)
    cosines = sorted(r["cosine"] for r in records)
    n = len(rel_l2s)
    return {
        "count": n,
        "rel_l2_min": rel_l2s[0],
        "rel_l2_mean": sum(rel_l2s) / n,
        "rel_l2_p95": rel_l2s[min(n - 1, int(0.95 * n))],
        "rel_l2_max": rel_l2s[-1],
        "cosine_min": cosines[0],
        "cosine_mean": sum(cosines) / n,
    }


def run_quantized_export(
    base_bf16_path: Path,
    output_path: Path,
    *,
    mode: str,
    devices: list[str],
    mse_scales: bool = True,
    w4_group_size: int = 16,
    w4_codebook_mode: str = "auto",
    error_threshold: float | None = None,
    overwrite: bool = False,
    base_sha: str | None = None,
) -> dict[str, Any]:
    """Quantize a folded BF16 checkpoint in parallel across ``devices`` with per-device work queues."""
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")

    started = time.perf_counter()
    if base_sha is None:
        base_sha = sha256_file(base_bf16_path)
    with safe_open(str(base_bf16_path), framework="pt", device="cpu") as f:
        base_meta = dict(f.metadata() or {})
        all_keys = list(f.keys())

    threshold = error_threshold if error_threshold is not None else (0.02 if mode == "int8_convrot" else 0.12)
    stage_dir = output_path.with_suffix(".staging")
    stage_dir.mkdir(parents=True, exist_ok=True)
    identity = {
        "base_bf16_sha256": base_sha,
        "recipe": f"{RECIPE_VERSION}-{mode}",
        "mode": mode,
        "mse_scales": bool(mse_scales) if mode == "int8_convrot" else False,
        "w4_group_size": w4_group_size if mode == "w4a8" else None,
        "w4_codebook_mode": w4_codebook_mode if mode == "w4a8" else None,
        "error_threshold": threshold,
    }
    manifest = stage_dir / "identity.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        if existing != identity:
            raise ValueError(
                f"Staging dir {stage_dir} belongs to another recipe/source; remove it to restart cleanly"
            )
    else:
        manifest.write_text(json.dumps(identity, indent=2))

    # Pre-warm Hadamard matrices per device on main thread for lock-free worker execution.
    cuda_fp8_map: dict[str, bool] = {}
    for dev in devices:
        build_hadamard(256, device=dev, dtype=torch.float32)
        cuda_fp8_map[dev] = _cuda_supports_fp8_cast(dev)

    mse_cfg = (
        OptimizationConfig(mode="mse", objective="weight", steps=17, iterations=3)
        if (mode == "int8_convrot" and mse_scales)
        else None
    )

    quant_keys: list[str] = []
    passthrough_keys: list[str] = []
    with safe_open(str(base_bf16_path), framework="pt", device="cpu") as f:
        for k in all_keys:
            t_slice = f.get_slice(k)
            shape = t_slice.get_shape()
            if len(shape) == 2 and bool(QUANTIZE_PATTERN.fullmatch(k)) and not bool(PROTECTED_PATTERN.search(k)):
                quant_keys.append(k)
            else:
                passthrough_keys.append(k)

    work_q: queue.Queue[str | None] = queue.Queue()
    for k in quant_keys:
        work_q.put(k)
    for _ in devices:
        work_q.put(None)

    records_by_key: dict[str, dict[str, Any]] = {}
    progress_lock = threading.Lock()
    done_count = 0

    def _device_worker(dev: str) -> None:
        nonlocal done_count
        while True:
            key = work_q.get()
            if key is None:
                return
            dest = stage_dir / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".safetensors")
            info_path = dest.with_suffix(".json")
            if dest.exists() and info_path.exists():
                record = json.loads(info_path.read_text())
                if sha256_file(dest) != record["file_sha256"]:
                    raise ValueError(f"Staged tensor hash mismatch for {key}")
            else:
                with safe_open(str(base_bf16_path), framework="pt", device="cpu") as f:
                    weight_cpu = f.get_tensor(key)

                if mode == "int8_convrot":
                    payload, record = _quantize_layer_int8_convrot(
                        key,
                        weight_cpu,
                        dev,
                        group_size=256,
                        mse_config=mse_cfg,
                        error_threshold=threshold,
                    )
                elif mode == "w4a8":
                    payload, record = _quantize_layer_w4a8(
                        key,
                        weight_cpu,
                        dev,
                        w4_group_size=w4_group_size,
                        convrot_groupsize=256,
                        codebook_mode=w4_codebook_mode,
                        error_threshold=threshold,
                        cuda_fp8_cast_ok=cuda_fp8_map[dev],
                    )
                else:
                    raise ValueError(f"Unsupported mode: {mode}")

                tmp = dest.with_suffix(".tmp")
                save_file(payload, str(tmp))
                os.replace(tmp, dest)
                record["file_sha256"] = sha256_file(dest)
                info_path.write_text(json.dumps(record))
                del weight_cpu, payload

            with progress_lock:
                records_by_key[key] = record
                done_count += 1
                if done_count % 20 == 0 or done_count == len(quant_keys):
                    print(
                        json.dumps(
                            {
                                "mode": mode,
                                "progress": f"{done_count}/{len(quant_keys)}",
                                "last_layer": key,
                                "rel_l2": round(record["rel_l2"], 6),
                                "cosine": round(record["cosine"], 6),
                                "device": record["device"],
                            }
                        ),
                        flush=True,
                    )

    # One dedicated worker thread per GPU keeps all devices dynamically load-balanced.
    with ThreadPoolExecutor(max_workers=max(1, len(devices))) as pool:
        futs = [pool.submit(_device_worker, dev) for dev in devices]
        for fut in futs:
            fut.result()

    # Assemble final safetensors atomically (protected tensors preserved untouched from base BF16)
    out_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(base_bf16_path), framework="pt", device="cpu") as f:
        for k in passthrough_keys:
            out_tensors[k] = f.get_tensor(k)

    for k in quant_keys:
        dest = stage_dir / (hashlib.sha256(k.encode("utf-8")).hexdigest() + ".safetensors")
        with safe_open(str(dest), framework="pt", device="cpu") as sf:
            for sk in sf.keys():
                out_tensors[sk] = sf.get_tensor(sk)

    ordered_records = [records_by_key[k] for k in quant_keys]
    summary = _summarize_records(ordered_records)
    out_meta = dict(base_meta)
    out_meta["recipe"] = identity["recipe"]
    out_meta["quantization_summary"] = json.dumps(
        {"mode": mode, "quantized_layers": len(ordered_records), **summary},
        separators=(",", ":"),
    )

    _write_atomic_safetensors(out_tensors, output_path, out_meta)
    del out_tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        **identity,
        "devices": devices,
        "quantized_layers": len(ordered_records),
        "protected_tensors": len(passthrough_keys),
        "summary": summary,
        "seconds": round(time.perf_counter() - started, 2),
        "output_bytes": output_path.stat().st_size,
        "output_sha256": sha256_file(output_path),
        "visual_quality_verified": False,
        "layers": ordered_records,
    }
    report_path = output_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                "exported": output_path.name,
                "mode": mode,
                "size_gb": round(report["output_bytes"] / (1024**3), 3),
                "seconds": report["seconds"],
                "summary": summary,
            }
        ),
        flush=True,
    )
    return report


def verify_protected_tensors(base_bf16_path: Path, quant_path: Path) -> int:
    """Verify every protected/non-quantized tensor is byte-identical to the BF16 base."""
    checked = 0
    with (
        safe_open(str(base_bf16_path), framework="pt", device="cpu") as fb,
        safe_open(str(quant_path), framework="pt", device="cpu") as fq,
    ):
        q_keys = set(fq.keys())
        for k in fb.keys():
            if bool(QUANTIZE_PATTERN.fullmatch(k)) and not bool(PROTECTED_PATTERN.search(k)):
                continue
            if k not in q_keys:
                raise AssertionError(f"Protected tensor missing in {quant_path.name}: {k}")
            tb = fb.get_tensor(k)
            tq = fq.get_tensor(k)
            if tb.dtype != tq.dtype or tb.shape != tq.shape or not torch.equal(tb, tq):
                raise AssertionError(f"Protected tensor modified in {quant_path.name}: {k}")
            checked += 1
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert and quantize Kandinsky-ImageSR-2.0 into native ComfyUI safetensors."
    )
    parser.add_argument("source", type=Path, help="Official transformer directory or single safetensors file")
    parser.add_argument("--bf16-output", type=Path, required=True, help="Output path for folded BF16 safetensors")
    parser.add_argument("--int8-output", type=Path, default=None, help="Output path for INT8 ConvRot-256 safetensors")
    parser.add_argument("--w4a8-output", type=Path, default=None, help="Output path for W4A8 G=16 safetensors")
    parser.add_argument("--devices", default="auto", help="Comma-separated devices (e.g. 'cuda:0,cuda:1') or 'auto'")
    parser.add_argument("--no-fuse-qkv", action="store_true", help="Keep separate to_query/to_key/to_value projections")
    parser.add_argument(
        "--mse-scales",
        dest="mse_scales",
        action="store_true",
        default=True,
        help="Enable weight-MSE per-row scale search for INT8 ConvRot (default: enabled)",
    )
    parser.add_argument(
        "--no-mse-scales",
        dest="mse_scales",
        action="store_false",
        help="Disable weight-MSE scale search (faster absmax INT8 ConvRot)",
    )
    parser.add_argument("--w4-group-size", type=int, default=16, help="W4A8 group size (default: 16)")
    parser.add_argument("--w4-codebook-mode", default="auto", choices=("auto", "fixed", "fit"))
    parser.add_argument("--int8-threshold", type=float, default=0.02)
    parser.add_argument("--w4a8-threshold", type=float, default=0.12)
    parser.add_argument("--source-ref", default=SOURCE_REPO_DEFAULT)
    parser.add_argument(
        "--modulation-source",
        type=Path,
        default=None,
        help="Directory or file with the first release's FP32 visual_modulation weights + time_embed_table "
        "(rebuilds exact FP32 tables for the upstream BF16-table release)",
    )
    parser.add_argument("--modulation-source-ref", default=MODULATION_SOURCE_REF_DEFAULT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    torch.set_float32_matmul_precision("highest")
    devices = resolve_devices(args.devices)
    print(json.dumps({"devices": devices, "fuse_qkv": not args.no_fuse_qkv, "mse_scales": args.mse_scales}), flush=True)

    # Stage 1: Folded (+ fused-QKV) BF16 base checkpoint
    base_sha: str | None = None
    if not args.bf16_output.exists() or args.overwrite:
        t0 = time.perf_counter()
        shards, source_cfg = _discover_source_files(args.source)
        mod_shards, mod_cfg = (None, None)
        if args.modulation_source is not None:
            mod_shards, mod_cfg = _discover_source_files(args.modulation_source)
        tensors, metadata, stats = build_folded_bf16_state_dict(
            shards,
            source_cfg,
            fuse_qkv=not args.no_fuse_qkv,
            source_ref=args.source_ref,
            modulation_shards=mod_shards,
            modulation_cfg=mod_cfg,
            modulation_source_ref=args.modulation_source_ref if mod_shards else None,
        )
        _write_atomic_safetensors(tensors, args.bf16_output, metadata)
        del tensors
        gc.collect()
        base_sha = sha256_file(args.bf16_output)
        bf16_report = {
            "source_files": {p.name: sha256_file(p) for p in shards},
            "modulation_source_files": {p.name: sha256_file(p) for p in (mod_shards or [])},
            "recipe": f"{RECIPE_VERSION}-bf16",
            **stats,
            "seconds": round(time.perf_counter() - t0, 2),
            "output_bytes": args.bf16_output.stat().st_size,
            "output_sha256": base_sha,
        }
        args.bf16_output.with_suffix(".report.json").write_text(json.dumps(bf16_report, indent=2))
        print(
            json.dumps(
                {
                    "exported": args.bf16_output.name,
                    "mode": "bf16",
                    "size_gb": round(bf16_report["output_bytes"] / (1024**3), 3),
                    "mod_fold_max_diff": stats["mod_fold_max_diff"],
                    "modulation_precision": stats["modulation_precision"],
                    "upstream_table_rel_l2_max": stats["upstream_table_rel_l2_max"],
                    "baked_timesteps": stats["baked_timesteps"],
                    "seconds": bf16_report["seconds"],
                }
            ),
            flush=True,
        )
    else:
        print(json.dumps({"reusing_existing_bf16": str(args.bf16_output)}), flush=True)
        base_sha = sha256_file(args.bf16_output)

    # Stage 2: Hero INT8 ConvRot-256
    if args.int8_output is not None:
        run_quantized_export(
            args.bf16_output,
            args.int8_output,
            mode="int8_convrot",
            devices=devices,
            mse_scales=args.mse_scales,
            error_threshold=args.int8_threshold,
            overwrite=args.overwrite,
            base_sha=base_sha,
        )
        protected = verify_protected_tensors(args.bf16_output, args.int8_output)
        print(json.dumps({"verified_protected_tensors": protected, "file": args.int8_output.name}), flush=True)

    # Stage 3: Ultra-Low-VRAM W4A8
    if args.w4a8_output is not None:
        run_quantized_export(
            args.bf16_output,
            args.w4a8_output,
            mode="w4a8",
            devices=devices,
            w4_group_size=args.w4_group_size,
            w4_codebook_mode=args.w4_codebook_mode,
            error_threshold=args.w4a8_threshold,
            overwrite=args.overwrite,
            base_sha=base_sha,
        )
        protected = verify_protected_tensors(args.bf16_output, args.w4a8_output)
        print(json.dumps({"verified_protected_tensors": protected, "file": args.w4a8_output.name}), flush=True)


if __name__ == "__main__":
    main()
