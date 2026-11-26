"""Boundary-aware Hanning tiling and 3-stage VRAM-optimal runner for Kandinsky-ImageSR-2.0.

Stage 1: Load FLUX.1 VAE once -> encode all bicubic 1024x1024 tiles -> compact CPU latents.
Stage 2: Load DiT once via ComfyUI model_management -> run all tiles back-to-back -> Euler step.
Stage 3: Load FLUX.1 VAE once -> decode corrected tiles -> Hanning blend on CPU -> crop.

Eliminates per-tile VAE <-> DiT VRAM ping-pong on 4 GB GPUs while staying exact to upstream.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils

from .model import (
    CREATIVITY_TIMESTEPS,
    DEFAULT_TIMESTEPS,
    VAE_SCALING_FACTOR,
    build_rope_3d,
)


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    """Pad NCHW tensor with replicate border to at least ``tile x tile``."""
    _, _, height, width = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate"), height, width


def boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    wy = 0.5 - 0.5 * torch.cos(2.0 * math.pi * torch.arange(height, device=device, dtype=torch.float32) / height)
    wx = 0.5 - 0.5 * torch.cos(2.0 * math.pi * torch.arange(width, device=device, dtype=torch.float32) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


def resolve_timestep(
    upscale_factor: int,
    creativity: int,
    one_step_t_override: float,
    baked_timesteps: tuple[float, ...],
) -> float:
    if one_step_t_override > 0.0:
        timestep = float(one_step_t_override)
    else:
        values = CREATIVITY_TIMESTEPS.get(upscale_factor)
        if values is not None and 0 <= creativity < len(values):
            timestep = values[creativity]
        else:
            timestep = DEFAULT_TIMESTEPS.get(upscale_factor, 0.244)
    if not any(abs(timestep - v) <= 1e-6 for v in baked_timesteps):
        raise ValueError(
            f"Requested timestep {timestep} is not in baked_timesteps: {list(baked_timesteps)}"
        )
    return timestep


def _upscale_single_image(
    model_patcher,
    vae,
    image_bhwc: torch.Tensor,
    upscale_factor: int,
    timestep: float,
    overlap: float,
    tile_batch_size: int,
) -> torch.Tensor:
    """Upscale one ComfyUI IMAGE tensor ``[1, H, W, 3]`` in [0, 1] using 3-stage tiling."""
    dit = model_patcher.model.diffusion_model
    tile_size = int(dit.baked_latent_size) * 8  # 1024 for baked_latent_size=128
    lq_tile = tile_size // upscale_factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))

    # ComfyUI IMAGE is BHWC [0, 1]; convert to NCHW float32 on CPU for bicubic tiling.
    nchw = image_bhwc[..., :3].permute(0, 3, 1, 2).contiguous().float().cpu()
    padded, orig_h, orig_w = pad_to_min_tile(nchw, lq_tile)
    tops = tile_positions(padded.shape[-2], lq_tile, stride)
    lefts = tile_positions(padded.shape[-1], lq_tile, stride)
    cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]
    num_tiles = len(cells)

    pbar = comfy.utils.ProgressBar(num_tiles * 3)

    # ---- Stage 1: Encode all tiles with FLUX.1 VAE loaded ONCE ----
    lq_latents_cpu: list[torch.Tensor] = []
    for row, col in cells:
        comfy.model_management.throw_exception_if_processing_interrupted()
        top, left = tops[row], lefts[col]
        lq_crop = padded[:, :, top : top + lq_tile, left : left + lq_tile]
        tile_hr = F.interpolate(
            lq_crop, size=(tile_size, tile_size), mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
        # ComfyUI VAE.encode expects BHWC [0, 1] and returns raw posterior.mode() latents.
        raw_latent = vae.encode(tile_hr.permute(0, 2, 3, 1).contiguous())
        scaled_latent = raw_latent.float() * VAE_SCALING_FACTOR
        lq_latents_cpu.append(scaled_latent.cpu())
        pbar.update(1)

    # ---- Stage 2: Load DiT ONCE and run all tiles back-to-back ----
    load_device = model_patcher.load_device
    compute_dtype = model_patcher.model.get_dtype_inference()
    if compute_dtype is None:
        compute_dtype = torch.bfloat16

    memory_required = model_patcher.model.memory_required(
        [tile_batch_size, dit.in_visual_dim, dit.baked_latent_size, dit.baked_latent_size]
    )
    comfy.model_management.load_models_gpu([model_patcher], memory_required=memory_required)

    # Compute invocation-scoped 3D RoPE once for all tiles (never persisted on model).
    pt, ph, pw = dit.patch_size
    freqs_cis = build_rope_3d(
        1 // pt,
        dit.baked_latent_size // ph,
        dit.baked_latent_size // pw,
        axes_dims=dit.axes_dims,
        scale_factor=dit.scale_factor,
        device=load_device,
    )
    timestep_index = dit.resolve_timestep_index(timestep)
    transformer_options = dict(model_patcher.model_options.get("transformer_options", {}))

    corrected_latents_cpu: list[torch.Tensor] = []
    for start in range(0, num_tiles, tile_batch_size):
        comfy.model_management.throw_exception_if_processing_interrupted()
        batch_slice = lq_latents_cpu[start : start + tile_batch_size]
        lq_batch = torch.cat(batch_slice, dim=0)
        cur_bsz = lq_batch.shape[0]
        t_idx = torch.full((cur_bsz,), timestep_index, device=load_device, dtype=torch.long)

        x_in = lq_batch.to(device=load_device, dtype=compute_dtype)
        pred = dit(x_in, t_idx, freqs_cis=freqs_cis, transformer_options=transformer_options)
        corrected = lq_batch - timestep * pred.float().cpu()
        for k in range(cur_bsz):
            corrected_latents_cpu.append(corrected[k : k + 1].contiguous())
        del x_in, pred, corrected
        pbar.update(cur_bsz)

    del freqs_cis, lq_latents_cpu

    # ---- Stage 3: Decode corrected tiles with FLUX.1 VAE loaded ONCE + CPU Hanning blend ----
    out_h = padded.shape[-2] * upscale_factor
    out_w = padded.shape[-1] * upscale_factor
    accumulator = torch.zeros((1, out_h, out_w, 3), dtype=torch.float32, device="cpu")
    weights = torch.zeros((1, out_h, out_w, 1), dtype=torch.float32, device="cpu")

    for (row, col), corr_latent in zip(cells, corrected_latents_cpu):
        comfy.model_management.throw_exception_if_processing_interrupted()
        decoded_bhwc = vae.decode(corr_latent / VAE_SCALING_FACTOR).float().cpu().clamp(0.0, 1.0)
        window = boundary_aware_window(
            tile_size,
            tile_size,
            top=row == 0,
            bottom=row == len(tops) - 1,
            left=col == 0,
            right=col == len(lefts) - 1,
            device="cpu",
        )[None, :, :, None]
        top_hr = tops[row] * upscale_factor
        left_hr = lefts[col] * upscale_factor
        accumulator[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += (
            decoded_bhwc[..., :3] * window
        )
        weights[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += window
        pbar.update(1)

    blended = (accumulator / weights.clamp_min(1e-6))[
        :, : orig_h * upscale_factor, : orig_w * upscale_factor, :
    ].clamp(0.0, 1.0)
    return blended.contiguous()


def upscale_images(
    model_patcher,
    vae,
    images: torch.Tensor,
    upscale_factor: int = 4,
    creativity: int = 4,
    overlap: float = 0.25,
    tile_batch_size: int = 1,
    one_step_t_override: float = 0.0,
) -> torch.Tensor:
    """Upscale a batch of ComfyUI IMAGE tensors ``[B, H, W, 3]``."""
    dit = model_patcher.model.diffusion_model
    timestep = resolve_timestep(
        upscale_factor=upscale_factor,
        creativity=creativity,
        one_step_t_override=one_step_t_override,
        baked_timesteps=dit.baked_timesteps,
    )
    results = []
    for idx in range(images.shape[0]):
        results.append(
            _upscale_single_image(
                model_patcher=model_patcher,
                vae=vae,
                image_bhwc=images[idx : idx + 1],
                upscale_factor=upscale_factor,
                timestep=timestep,
                overlap=overlap,
                tile_batch_size=tile_batch_size,
            )
        )
    return torch.cat(results, dim=0)
