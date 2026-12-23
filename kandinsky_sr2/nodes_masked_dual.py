"""Masked Dual-Creativity 1-step SR node for Kandinsky-ImageSR-2.0.

Encodes all tiles once, runs the DiT once across base and protect tile subsets, and blends
in pixel space using a replicate-padded feathered mask with zero-weight guards.
"""

from __future__ import annotations

import json
import math
from typing import Any

import torch
import torch.nn.functional as F
from comfy_api.latest import io

import comfy.model_management
import comfy.utils

from .model import DEFAULT_BAKED_TIMESTEPS, UPSCALE_FACTORS, VAE_SCALING_FACTOR
from .tiling import (
    VAE_DECODE_MODES,
    _VAE_DECODE_MODE_ALIASES,
    _choose_blend_device,
    _cuda_ctx,
    _decode_latent_patch_view,
    _decode_stitched_latent_single_pass,
    _decoder_view_context,
    _edge_flags,
    _encode_batch_tiles,
    _ensure_vae_resident,
    _get_cached_window,
    _is_accelerated_flux_vae,
    _resolve_bf16_or_fp32,
    _run_dit_stage_batch,
    _validate_model_and_vae,
    pad_to_min_tile,
    resolve_timestep,
    tile_positions,
    upscale_images,
)

_TIMESTEP_OVERRIDE_OPTIONS: list[str] = ["auto"] + [f"{t:g}" for t in DEFAULT_BAKED_TIMESTEPS]


def _gaussian_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    return k / k.sum()


def prepare_protect_masks(
    protect_mask: torch.Tensor | None,
    batch_size: int,
    out_h: int,
    out_w: int,
    *,
    feather_px: int = 24,
) -> list[torch.Tensor | None]:
    """Upsample protect_mask to (out_h, out_w) and apply replicate-padded Gaussian feathering.

    Replicate padding ensures an all-ones mask stays exactly 1.0 along image borders.
    """
    if protect_mask is None:
        return [None] * batch_size

    m = protect_mask.detach().float().cpu()
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        m = m[..., 0] if m.shape[-1] in (1, 3, 4) else m[:, 0]
    if m.ndim != 3:
        raise ValueError(f"Expected 2D/3D/4D protect_mask, got shape {tuple(protect_mask.shape)}")

    if m.shape[0] == 1 and batch_size > 1:
        m = m.expand(batch_size, -1, -1).contiguous()
    elif m.shape[0] != batch_size:
        raise ValueError(
            f"protect_mask batch size ({m.shape[0]}) does not match image batch size ({batch_size})."
        )

    out_masks: list[torch.Tensor | None] = []
    for idx in range(batch_size):
        mi = m[idx : idx + 1].unsqueeze(1)  # [1, 1, h_in, w_in]
        if float(mi.max().item()) <= 1e-3:
            out_masks.append(None)
            continue
        if mi.shape[-2] != out_h or mi.shape[-1] != out_w:
            mi = F.interpolate(mi, size=(out_h, out_w), mode="bilinear", align_corners=False)
        mi = mi.clamp(0.0, 1.0)
        if feather_px > 0:
            sigma = max(0.5, float(feather_px) / 3.0)
            k1 = _gaussian_kernel_1d(sigma, mi.device)
            rad = k1.numel() // 2
            # Separable replicate-padded Gaussian blur preserves exact 1.0 on full masks.
            kx = k1.view(1, 1, 1, -1)
            ky = k1.view(1, 1, -1, 1)
            mi = F.conv2d(F.pad(mi, (rad, rad, 0, 0), mode="replicate"), kx)
            mi = F.conv2d(F.pad(mi, (0, 0, rad, rad), mode="replicate"), ky)
            mi = mi.clamp(0.0, 1.0)
        out_masks.append(mi[0, 0])  # [out_h, out_w]
    return out_masks


def _partition_tiles_against_mask(
    plan: dict[str, Any],
    mask_hw: torch.Tensor | None,
    upscale_factor: int,
    tile_size: int,
) -> tuple[list[int], list[int], list[int]]:
    """Partition tile indices into (base_only, protect_only, mixed) using the post-feather mask."""
    cells = plan["cells"]
    if mask_hw is None:
        return list(range(len(cells))), [], []

    tops = plan["tops"]
    lefts = plan["lefts"]
    orig_out_h = plan["orig_h"] * upscale_factor
    orig_out_w = plan["orig_w"] * upscale_factor

    base_only: list[int] = []
    protect_only: list[int] = []
    mixed: list[int] = []

    for tidx, (row, col) in enumerate(cells):
        y0 = tops[row] * upscale_factor
        x0 = lefts[col] * upscale_factor
        y1 = min(y0 + tile_size, orig_out_h)
        x1 = min(x0 + tile_size, orig_out_w)
        patch = mask_hw[y0:y1, x0:x1]
        if patch.numel() == 0:
            base_only.append(tidx)
            continue
        pmax = float(patch.max().item())
        pmin = float(patch.min().item())
        if pmax <= 1e-3:
            base_only.append(tidx)
        elif pmin >= 1.0 - 1e-3:
            protect_only.append(tidx)
        else:
            mixed.append(tidx)
    return base_only, protect_only, mixed


def _blend_base_and_protect_pixel(
    base_rgb: torch.Tensor,
    base_w: torch.Tensor,
    prot_rgb: torch.Tensor,
    prot_w: torch.Tensor,
    mask_hw: torch.Tensor,
) -> torch.Tensor:
    """Zero-weight-safe pixel blend preventing 0*NaN or 1e-3*black in protect_only/base_only centers."""
    m = mask_hw[None, :, :, None].to(device=base_rgb.device, dtype=torch.float32)
    m_eff = torch.where(base_w <= 0.0, torch.ones_like(m), m)
    m_eff = torch.where(prot_w <= 0.0, torch.zeros_like(m_eff), m_eff)
    return (base_rgb * (1.0 - m_eff) + prot_rgb * m_eff).clamp(0.0, 1.0)


def _decode_dual_batch_tiles(
    vae,
    dit,
    plans: list[dict[str, Any]],
    partitions: list[tuple[list[int], list[int], list[int]]],
    masks_hw: list[torch.Tensor | None],
    base_corrected: list[dict[int, torch.Tensor]],
    prot_corrected: list[dict[int, torch.Tensor]],
    upscale_factor: int,
    tile_size: int,
    vae_decode_mode: str,
    pbar,
) -> list[torch.Tensor]:
    """Stage 3 for Masked Dual: single resident VAE pass decoding base + protect subsets safely."""
    accelerated = _is_accelerated_flux_vae(vae)
    use_fused_norm = vae_decode_mode in ("fast_pixel_blend", "fast_latent_blend", "bf16_fused_pixel_blend")
    use_fp16_conv = vae_decode_mode in ("fast_pixel_blend", "fast_latent_blend")
    lat_tile = int(dit.baked_latent_size)

    def _run_with_view(decode_view, target_dtype: torch.dtype, fallback_dtype: torch.dtype):
        outputs: list[torch.Tensor] = []
        device = getattr(vae, "device", torch.device("cpu"))

        for plan, (base_only, prot_only, mixed), mask_hw, base_map, prot_map in zip(
            plans, partitions, masks_hw, base_corrected, prot_corrected
        ):
            tops = plan["tops"]
            lefts = plan["lefts"]
            cells = plan["cells"]
            lq_tile = plan["lq_tile"]
            orig_h = plan["orig_h"]
            orig_w = plan["orig_w"]
            out_h = plan["padded_h"] * upscale_factor
            out_w = plan["padded_w"] * upscale_factor
            crop_h = orig_h * upscale_factor
            crop_w = orig_w * upscale_factor

            if vae_decode_mode == "fast_latent_blend":
                lat_h = out_h // 8
                lat_w = out_w // 8
                lat_dev = _choose_blend_device(
                    device if decode_view is not None else torch.device("cpu"),
                    dit.out_visual_dim * lat_h * lat_w,
                )

                # 1. Stitch full base latent grid (filling protect_only tiles with protect latents so zero gaps).
                base_lat_acc = torch.zeros((1, dit.out_visual_dim, lat_h, lat_w), dtype=torch.float32, device=lat_dev)
                base_lat_wgt = torch.zeros((1, 1, lat_h, lat_w), dtype=torch.float32, device=lat_dev)
                lat_win_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}

                for tidx, (row, col) in enumerate(cells):
                    corr = base_map.get(tidx, prot_map.get(tidx))
                    top_lat = (tops[row] * upscale_factor) // 8
                    left_lat = (lefts[col] * upscale_factor) // 8
                    top_flat, bottom_flat = _edge_flags(tops, row, lq_tile)
                    left_flat, right_flat = _edge_flags(lefts, col, lq_tile)
                    win_lat = _get_cached_window(
                        lat_win_cache,
                        lat_tile,
                        lat_tile,
                        top=top_flat,
                        bottom=bottom_flat,
                        left=left_flat,
                        right=right_flat,
                        device=lat_dev,
                        spatial_rank="nchw",
                    )
                    corr_dev = corr.to(device=lat_dev) / VAE_SCALING_FACTOR
                    base_lat_acc[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += corr_dev * win_lat
                    base_lat_wgt[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += win_lat

                stitched_base = base_lat_acc / base_lat_wgt.clamp_min(1e-6)
                del base_lat_acc, base_lat_wgt

                base_rgb_full = _decode_stitched_latent_single_pass(
                    vae,
                    stitched_base,
                    decode_view,
                    target_dtype,
                    fallback_dtype,
                    pbar=pbar,
                    pbar_budget=len(cells),
                )[:, :crop_h, :crop_w, :].clamp(0.0, 1.0)

                prot_indices = sorted(set(prot_only) | set(mixed))
                if not prot_indices or mask_hw is None:
                    del stitched_base, lat_win_cache
                    outputs.append(base_rgb_full.contiguous())
                    continue

                # 2. Stitch protect latents over full grid (non-protect tiles filled with base so GroupNorm never sees zeros),
                #    then decode ONLY a padded bounding box around protect tiles.
                prot_lat_acc = torch.zeros((1, dit.out_visual_dim, lat_h, lat_w), dtype=torch.float32, device=lat_dev)
                prot_lat_wgt = torch.zeros((1, 1, lat_h, lat_w), dtype=torch.float32, device=lat_dev)
                min_y, max_y, min_x, max_x = lat_h, 0, lat_w, 0

                for tidx, (row, col) in enumerate(cells):
                    corr = prot_map.get(tidx, base_map.get(tidx))
                    top_lat = (tops[row] * upscale_factor) // 8
                    left_lat = (lefts[col] * upscale_factor) // 8
                    if tidx in prot_map:
                        min_y = min(min_y, top_lat)
                        max_y = max(max_y, top_lat + lat_tile)
                        min_x = min(min_x, left_lat)
                        max_x = max(max_x, left_lat + lat_tile)
                    top_flat, bottom_flat = _edge_flags(tops, row, lq_tile)
                    left_flat, right_flat = _edge_flags(lefts, col, lq_tile)
                    win_lat = _get_cached_window(
                        lat_win_cache,
                        lat_tile,
                        lat_tile,
                        top=top_flat,
                        bottom=bottom_flat,
                        left=left_flat,
                        right=right_flat,
                        device=lat_dev,
                        spatial_rank="nchw",
                    )
                    corr_dev = corr.to(device=lat_dev) / VAE_SCALING_FACTOR
                    prot_lat_acc[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += corr_dev * win_lat
                    prot_lat_wgt[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += win_lat

                stitched_prot = prot_lat_acc / prot_lat_wgt.clamp_min(1e-6)
                del prot_lat_acc, prot_lat_wgt, stitched_base, lat_win_cache

                pad_lat = 8  # 64 px receptive-field margin
                cy0 = max(0, min_y - pad_lat)
                cy1 = min(lat_h, max_y + pad_lat)
                cx0 = max(0, min_x - pad_lat)
                cx1 = min(lat_w, max_x + pad_lat)
                prot_crop_rgb = _decode_stitched_latent_single_pass(
                    vae,
                    stitched_prot[:, :, cy0:cy1, cx0:cx1].contiguous(),
                    decode_view,
                    target_dtype,
                    fallback_dtype,
                    pbar=pbar,
                    pbar_budget=len(prot_indices),
                )
                del stitched_prot

                # Blend cropped protect region into base_rgb_full using mask_hw.
                py0, py1 = cy0 * 8, min(cy1 * 8, crop_h)
                px0, px1 = cx0 * 8, min(cx1 * 8, crop_w)
                ph, pw = py1 - py0, px1 - px0
                out_full = base_rgb_full.clone()
                m_sub = mask_hw[py0:py1, px0:px1][None, :, :, None]
                out_full[:, py0:py1, px0:px1, :] = (
                    base_rgb_full[:, py0:py1, px0:px1, :] * (1.0 - m_sub)
                    + prot_crop_rgb[:, :ph, :pw, :] * m_sub
                ).clamp(0.0, 1.0)
                outputs.append(out_full.contiguous())
                continue

            # Pixel-blend modes: decode base subset and protect subset separately with zero-weight guards.
            blend_dev = _choose_blend_device(
                device if decode_view is not None else torch.device("cpu"), out_h * out_w * 3
            )
            win_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}

            def _decode_subset(corr_map: dict[int, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
                acc = torch.zeros((1, out_h, out_w, 3), dtype=torch.float32, device=blend_dev)
                wgt = torch.zeros((1, out_h, out_w, 1), dtype=torch.float32, device=blend_dev)
                for tidx in sorted(corr_map.keys()):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    row, col = cells[tidx]
                    raw = corr_map[tidx] / VAE_SCALING_FACTOR
                    if decode_view is not None:
                        dec = _decode_latent_patch_view(decode_view, device, raw, target_dtype, fallback_dtype)
                        if dec.device != blend_dev:
                            dec = dec.to(device=blend_dev)
                    else:
                        dec = vae.decode(raw).float().to(device=blend_dev).clamp_(0.0, 1.0)
                    top_flat, bottom_flat = _edge_flags(tops, row, lq_tile)
                    left_flat, right_flat = _edge_flags(lefts, col, lq_tile)
                    window = _get_cached_window(
                        win_cache,
                        tile_size,
                        tile_size,
                        top=top_flat,
                        bottom=bottom_flat,
                        left=left_flat,
                        right=right_flat,
                        device=blend_dev,
                        spatial_rank="bhwc",
                    )
                    top_hr = tops[row] * upscale_factor
                    left_hr = lefts[col] * upscale_factor
                    acc[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += dec[..., :3] * window
                    wgt[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += window
                    pbar.update(1)
                rgb = torch.where(wgt > 0.0, acc / wgt.clamp_min(1e-6), torch.zeros_like(acc))
                rgb = rgb[:, :crop_h, :crop_w, :].clamp(0.0, 1.0).cpu()
                wgt_c = wgt[:, :crop_h, :crop_w, :].cpu()
                del acc, wgt
                return rgb, wgt_c

            base_rgb, base_w = _decode_subset(base_map)
            prot_rgb, prot_w = _decode_subset(prot_map)
            del win_cache

            if mask_hw is None:
                outputs.append(base_rgb.contiguous())
            else:
                blended = _blend_base_and_protect_pixel(base_rgb, base_w, prot_rgb, prot_w, mask_hw)
                outputs.append(blended.contiguous())
        return outputs

    if accelerated:
        with _cuda_ctx(vae.device):
            headroom = (1024 << 20) if vae_decode_mode == "fast_latent_blend" else (1200 << 20)
            _ensure_vae_resident(vae, headroom_bytes=headroom)
            fallback_dtype = _resolve_bf16_or_fp32(vae.device)
            with _decoder_view_context(
                vae, use_fused_norm=use_fused_norm, use_fp16_conv=use_fp16_conv
            ) as (decode_view, target_dtype):
                return _run_with_view(decode_view, target_dtype, fallback_dtype)

    return _run_with_view(None, torch.float32, torch.float32)


def upscale_images_masked_dual(
    model_patcher,
    vae,
    images: torch.Tensor,
    *,
    upscale_factor: int = 4,
    protect_mask: torch.Tensor | None = None,
    creativity_base: int = 6,
    creativity_protect: int = 2,
    feather_px: int = 24,
    overlap: float = 0.25,
    tile_batch_size: int = 1,
    one_step_t_override_base: float | str = "auto",
    one_step_t_override_protect: float | str = "auto",
    vae_decode_mode: str = "fast_pixel_blend",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run Masked Dual-Creativity Kandinsky ImageSR 2.0 across a batch [B, H, W, 3]."""
    if upscale_factor not in UPSCALE_FACTORS:
        raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor!r}")

    vae_decode_mode = _VAE_DECODE_MODE_ALIASES.get(vae_decode_mode, vae_decode_mode)
    if vae_decode_mode not in VAE_DECODE_MODES:
        raise ValueError(
            f"Unsupported vae_decode_mode {vae_decode_mode!r}; expected one of {VAE_DECODE_MODES}"
        )

    dit = _validate_model_and_vae(model_patcher, vae)
    if getattr(dit, "flash_layout", None) is not None:
        raise ValueError(
            "Masked Dual Upscale mixes two creativities per 1024 px DiT tile, but Flash runs one shared "
            "latent per image. Load a 4B checkpoint, or use 'Kandinsky ImageSR 2.0 Upscale' with Flash."
        )
    t_base = resolve_timestep(upscale_factor, creativity_base, one_step_t_override_base, dit.baked_timesteps)
    t_protect = resolve_timestep(upscale_factor, creativity_protect, one_step_t_override_protect, dit.baked_timesteps)

    B, H, W = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    out_h, out_w = H * upscale_factor, W * upscale_factor
    masks_hw = prepare_protect_masks(protect_mask, B, out_h, out_w, feather_px=feather_px)

    lat_tile = int(dit.baked_latent_size)
    tile_size = lat_tile * 8
    lq_tile = tile_size // upscale_factor
    latent_align = max(1, 8 // upscale_factor) if vae_decode_mode == "fast_latent_blend" else 1
    raw_stride = max(1, int(lq_tile * (1.0 - overlap)))
    stride = max(latent_align, (raw_stride // latent_align) * latent_align)

    plans: list[dict[str, Any]] = []
    partitions: list[tuple[list[int], list[int], list[int]]] = []
    total_tiles = 0
    total_base_only = 0
    total_prot_only = 0
    total_mixed = 0

    for idx in range(B):
        nchw = images[idx : idx + 1, ..., :3].permute(0, 3, 1, 2).contiguous().float().cpu()
        padded, orig_h, orig_w = pad_to_min_tile(nchw, lq_tile, align=latent_align)
        tops = tile_positions(padded.shape[-2], lq_tile, stride)
        lefts = tile_positions(padded.shape[-1], lq_tile, stride)
        cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]
        plan = {
            "padded_nchw": padded,
            "padded_h": padded.shape[-2],
            "padded_w": padded.shape[-1],
            "orig_h": orig_h,
            "orig_w": orig_w,
            "tops": tops,
            "lefts": lefts,
            "cells": cells,
            "lq_tile": lq_tile,
        }
        b_only, p_only, mix = _partition_tiles_against_mask(plan, masks_hw[idx], upscale_factor, tile_size)
        plans.append(plan)
        partitions.append((b_only, p_only, mix))
        total_tiles += len(cells)
        total_base_only += len(b_only)
        total_prot_only += len(p_only)
        total_mixed += len(mix)

    stats = {
        "factor": upscale_factor,
        "creativity_base": int(creativity_base),
        "creativity_protect": int(creativity_protect),
        "t_base": t_base,
        "t_protect": t_protect,
        "base_tiles": total_base_only,
        "protect_tiles": total_prot_only,
        "mixed_tiles": total_mixed,
        "total_tiles": total_tiles,
    }

    # Fast exact fallbacks when mask is completely empty or completely full (bit-identical to single-pass node).
    if (total_prot_only == 0 and total_mixed == 0) or abs(t_base - t_protect) <= 1e-6:
        out = upscale_images(
            model_patcher=model_patcher,
            vae=vae,
            images=images,
            upscale_factor=upscale_factor,
            creativity=creativity_base,
            overlap=overlap,
            tile_batch_size=tile_batch_size,
            one_step_t_override=one_step_t_override_base,
            vae_decode_mode=vae_decode_mode,
        )
        return out, stats

    if total_base_only == 0 and total_mixed == 0:
        out = upscale_images(
            model_patcher=model_patcher,
            vae=vae,
            images=images,
            upscale_factor=upscale_factor,
            creativity=creativity_protect,
            overlap=overlap,
            tile_batch_size=tile_batch_size,
            one_step_t_override=one_step_t_override_protect,
            vae_decode_mode=vae_decode_mode,
        )
        return out, stats

    base_dit_count = total_base_only + total_mixed
    prot_dit_count = total_prot_only + total_mixed
    pbar = comfy.utils.ProgressBar(total_tiles + base_dit_count + prot_dit_count + base_dit_count + prot_dit_count)

    # Stage 1: Encode every tile once while FLUX.1 VAE is resident.
    all_lq_latents = _encode_batch_tiles(vae, plans, tile_size, pbar)
    for plan in plans:
        plan.pop("padded_nchw", None)

    # Stage 2: Load DiT once; run base subset at t_base and protect subset at t_protect back-to-back.
    base_inputs: list[list[torch.Tensor]] = []
    base_idx_lists: list[list[int]] = []
    prot_inputs: list[list[torch.Tensor]] = []
    prot_idx_lists: list[list[int]] = []

    for img_latents, (b_only, p_only, mix) in zip(all_lq_latents, partitions):
        b_ids = sorted(set(b_only) | set(mix))
        p_ids = sorted(set(p_only) | set(mix))
        base_idx_lists.append(b_ids)
        prot_idx_lists.append(p_ids)
        base_inputs.append([img_latents[i] for i in b_ids])
        prot_inputs.append([img_latents[i] for i in p_ids])

    base_out_lists = (
        _run_dit_stage_batch(model_patcher, dit, base_inputs, t_base, tile_batch_size, pbar)
        if base_dit_count > 0
        else [[] for _ in range(B)]
    )
    prot_out_lists = (
        _run_dit_stage_batch(model_patcher, dit, prot_inputs, t_protect, tile_batch_size, pbar)
        if prot_dit_count > 0
        else [[] for _ in range(B)]
    )
    del all_lq_latents, base_inputs, prot_inputs

    base_corrected = [dict(zip(ids, lats)) for ids, lats in zip(base_idx_lists, base_out_lists)]
    prot_corrected = [dict(zip(ids, lats)) for ids, lats in zip(prot_idx_lists, prot_out_lists)]

    # Stage 3: Decode and blend in pixel space with zero-weight guards.
    results = _decode_dual_batch_tiles(
        vae,
        dit,
        plans,
        partitions,
        masks_hw,
        base_corrected,
        prot_corrected,
        upscale_factor,
        tile_size,
        vae_decode_mode,
        pbar,
    )
    return torch.cat(results, dim=0), stats


class KandinskyImageSR2MaskedDualUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSR2MaskedDualUpscale",
            display_name="Kandinsky ImageSR 2.0 Upscale (Masked Dual)",
            category="image/upscaling",
            description="Single-encode dual-creativity 1-step SR (x1/x2/x4): applies creativity_protect inside protect_mask and creativity_base elsewhere.",
            inputs=[
                # Any-type ("*") inputs receive slot 0 when this node is bypassed, so IMAGE goes first.
                io.Image.Input("image"),
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Int.Input(
                    "upscale_factor",
                    default=4,
                    min=1,
                    max=4,
                    step=1,
                    tooltip="1 (native-resolution enhancement), 2 or 4. Other values are rejected.",
                ),
                io.Int.Input("creativity_base", default=6, min=0, max=8, step=1),
                io.Int.Input("creativity_protect", default=2, min=0, max=8, step=1),
                io.Int.Input("feather_px", default=24, min=0, max=128, step=2),
                io.Float.Input("overlap", default=0.25, min=0.0, max=0.75, step=0.05),
                io.Int.Input("tile_batch_size", default=1, min=1, max=8, step=1),
                io.Combo.Input("one_step_t_override_base", options=_TIMESTEP_OVERRIDE_OPTIONS, default="auto"),
                io.Combo.Input("one_step_t_override_protect", options=_TIMESTEP_OVERRIDE_OPTIONS, default="auto"),
                io.Combo.Input("vae_decode_mode", options=list(VAE_DECODE_MODES), default="fast_pixel_blend"),
                io.Mask.Input("protect_mask", optional=True),
            ],
            outputs=[
                io.Image.Output(display_name="image"),
                io.String.Output(display_name="stats"),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        model,
        vae,
        upscale_factor: int = 4,
        creativity_base: int = 6,
        creativity_protect: int = 2,
        feather_px: int = 24,
        overlap: float = 0.25,
        tile_batch_size: int = 1,
        one_step_t_override_base: str = "auto",
        one_step_t_override_protect: str = "auto",
        vae_decode_mode: str = "fast_pixel_blend",
        protect_mask: torch.Tensor | None = None,
    ) -> io.NodeOutput:
        out, stats = upscale_images_masked_dual(
            model_patcher=model,
            vae=vae,
            images=image,
            upscale_factor=int(upscale_factor),
            protect_mask=protect_mask,
            creativity_base=int(creativity_base),
            creativity_protect=int(creativity_protect),
            feather_px=int(feather_px),
            overlap=float(overlap),
            tile_batch_size=int(tile_batch_size),
            one_step_t_override_base=one_step_t_override_base,
            one_step_t_override_protect=one_step_t_override_protect,
            vae_decode_mode=vae_decode_mode,
        )
        return io.NodeOutput(out, json.dumps(stats))
