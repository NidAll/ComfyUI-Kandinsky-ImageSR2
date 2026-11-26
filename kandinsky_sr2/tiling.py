"""Boundary-aware Hanning tiling and 3-stage VRAM-optimal runner for Kandinsky-ImageSR-2.0.

Stage 1: Load FLUX.1 VAE resident on GPU once -> exact BF16 encode all bicubic 1024x1024 tiles -> CPU latents.
Stage 2: Load DiT once via ComfyUI model_management -> run all tiles back-to-back -> Euler step.
Stage 3: Free DiT VRAM if needed -> load FLUX.1 VAE resident once -> fast comfy-kitchen fused_norm +
         fp16_conv3d decode (single-pass latent-space Hanning blend or pixel-space blend) -> CPU crop.

Eliminates:
  - ComfyUI's memory_used_decode overestimation leaving 0 MB of the 160 MB VAE on GPU,
  - Per-tile OOM fallback into ComfyUI's 3-pass decode_tiled_ (~6.5s/tile -> ~0.73s/tile),
  - Redundant overlap decoding in multi-tile upscales (latent-space Hanning blend -> ~3.8s for 2048px at 645 MB peak).
"""

from __future__ import annotations

from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.quant_ops
import comfy.utils

from .model import (
    CREATIVITY_TIMESTEPS,
    DEFAULT_TIMESTEPS,
    VAE_SCALING_FACTOR,
    build_rope_3d,
)

VAE_DECODE_MODES = (
    "fast_latent_blend",
    "fast_pixel_blend",
    "exact_bf16_pixel_blend",
)

# Sweet-spot single-pass decode tile in latent pixels (96*8 = 768px, ~645 MB peak VRAM on CUDA).
_FAST_DECODE_TILE_LAT = 96
_FAST_DECODE_OVERLAP_LAT = 12


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: torch.Tensor, tile: int, align: int = 1) -> tuple[torch.Tensor, int, int]:
    """Pad NCHW tensor with replicate border to at least ``tile x tile`` and divisible by ``align``."""
    _, _, height, width = image.shape
    target_h = max(tile, ((height + align - 1) // align) * align)
    target_w = max(tile, ((width + align - 1) // align) * align)
    pad_h = target_h - height
    pad_w = target_w - width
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
    wy = 0.5 - 0.5 * torch.cos(
        2.0 * math.pi * torch.arange(height, device=device, dtype=torch.float32) / height
    )
    wx = 0.5 - 0.5 * torch.cos(
        2.0 * math.pi * torch.arange(width, device=device, dtype=torch.float32) / width
    )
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


def _is_accelerated_flux_vae(vae) -> bool:
    """True when ``vae`` is a standard ComfyUI AutoencoderKL/AutoencodingEngine on CUDA with kitchen ops."""
    if not comfy.quant_ops._CK_AVAILABLE:
        return False
    fsm = getattr(vae, "first_stage_model", None)
    patcher = getattr(vae, "patcher", None)
    device = getattr(vae, "device", None)
    if fsm is None or patcher is None or device is None:
        return False
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    dec = getattr(fsm, "decoder", None)
    enc = getattr(fsm, "encoder", None)
    return (
        dec is not None
        and enc is not None
        and hasattr(dec, "fused_norm")
        and hasattr(fsm, "encode")
        and hasattr(fsm, "decode")
    )


def _ensure_vae_resident(vae, headroom_bytes: int = 1536 << 20) -> None:
    """Ensure the ~160 MB VAE is fully resident on GPU with headroom, evicting larger models if needed."""
    device = vae.device
    free_mem = comfy.model_management.get_free_memory(device)
    needed = headroom_bytes + int(vae.patcher.model_size())
    if free_mem < needed:
        comfy.model_management.free_memory(needed, device, keep_loaded=[vae.patcher])
        comfy.model_management.soft_empty_cache()
    comfy.model_management.load_models_gpu([vae.patcher], force_full_load=True)


@contextmanager
def _kitchen_decoder_context(vae, use_fp16_conv: bool):
    """Temporarily enable comfy-kitchen fused_norm (+ optional fp16_conv3d) on decoder; always restores state."""
    fsm = vae.first_stage_model
    dec = fsm.decoder
    device = vae.device

    saved_fused: list[tuple[torch.nn.Module, bool]] = []
    for mod in dec.modules():
        if hasattr(mod, "fused_norm"):
            saved_fused.append((mod, bool(mod.fused_norm)))
            mod.fused_norm = True

    orig_dtype = next(dec.parameters()).dtype
    pqc = getattr(fsm, "post_quant_conv", None)
    pqc_orig_dtype = next(pqc.parameters()).dtype if (pqc is not None and any(True for _ in pqc.parameters())) else None
    orig_fp16_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)

    target_dtype = torch.float16 if use_fp16_conv else getattr(vae, "vae_dtype", torch.bfloat16)
    if target_dtype not in (torch.float16, torch.bfloat16):
        target_dtype = torch.bfloat16

    try:
        dec.to(device=device, dtype=target_dtype)
        if pqc is not None and pqc_orig_dtype is not None:
            pqc.to(device=device, dtype=target_dtype)
        if use_fp16_conv and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
        yield target_dtype
    finally:
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = orig_fp16_acc
        for mod, prev in saved_fused:
            mod.fused_norm = prev
        if next(dec.parameters()).dtype != orig_dtype:
            dec.to(device=device, dtype=orig_dtype)
        if pqc is not None and pqc_orig_dtype is not None and next(pqc.parameters()).dtype != pqc_orig_dtype:
            pqc.to(device=device, dtype=pqc_orig_dtype)


def _decode_latent_patch_fast(vae, latent_nchw: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Decode one raw unscaled latent ``[1, 16, h, w]`` -> BHWC float32 [0, 1] on CPU with NaN fallback."""
    fsm = vae.first_stage_model
    device = vae.device
    z_in = latent_nchw.to(device=device, dtype=target_dtype)
    out = fsm.decode(z_in)
    if target_dtype == torch.float16 and not bool(torch.isfinite(out).all()):
        # Automatic safety retry in BF16 fused_norm if an extreme latent ever overflows FP16.
        del out, z_in
        torch.cuda.empty_cache()
        prev_acc = getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)
        try:
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = False
            fsm.decoder.to(device=device, dtype=torch.bfloat16)
            out = fsm.decode(latent_nchw.to(device=device, dtype=torch.bfloat16))
        finally:
            fsm.decoder.to(device=device, dtype=target_dtype)
            if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                torch.backends.cuda.matmul.allow_fp16_accumulation = prev_acc
    rgb = out.float().clamp_(-1.0, 1.0).add_(1.0).mul_(0.5).movedim(1, -1).cpu().contiguous()
    del out
    return rgb


def _encode_tiles(
    vae,
    padded_nchw: torch.Tensor,
    tops: list[int],
    lefts: list[int],
    cells: list[tuple[int, int]],
    lq_tile: int,
    tile_size: int,
    pbar,
) -> list[torch.Tensor]:
    """Stage 1: Encode all bicubic 1024x1024 tiles with resident exact BF16 VAE when available."""
    lq_latents_cpu: list[torch.Tensor] = []
    accelerated = _is_accelerated_flux_vae(vae)
    if accelerated:
        _ensure_vae_resident(vae, headroom_bytes=1600 << 20)
        enc_dtype = getattr(vae, "vae_dtype", torch.bfloat16)
        if enc_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            enc_dtype = torch.bfloat16
        vae.first_stage_model.encoder.to(device=vae.device, dtype=enc_dtype)

    for row, col in cells:
        comfy.model_management.throw_exception_if_processing_interrupted()
        top, left = tops[row], lefts[col]
        lq_crop = padded_nchw[:, :, top : top + lq_tile, left : left + lq_tile]
        tile_hr = F.interpolate(
            lq_crop, size=(tile_size, tile_size), mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
        if accelerated:
            x_in = (tile_hr * 2.0 - 1.0).to(device=vae.device, dtype=enc_dtype)
            raw_latent = vae.first_stage_model.encode(x_in)
            scaled_latent = raw_latent.float().mul_(VAE_SCALING_FACTOR).cpu()
            del x_in, raw_latent
        else:
            raw_latent = vae.encode(tile_hr.permute(0, 2, 3, 1).contiguous())
            scaled_latent = raw_latent.float() * VAE_SCALING_FACTOR
            scaled_latent = scaled_latent.cpu()
        lq_latents_cpu.append(scaled_latent)
        pbar.update(1)
    return lq_latents_cpu


def _decode_stitched_latent_single_pass(
    vae,
    stitched_latent: torch.Tensor,
    use_fp16_conv: bool,
    pbar,
    pbar_budget: int,
) -> torch.Tensor:
    """Decode one stitched raw latent ``[1, 16, H_lat, W_lat]`` in a single non-OOM pass."""
    _, _, h_lat, w_lat = stitched_latent.shape
    out_h, out_w = h_lat * 8, w_lat * 8
    accelerated = _is_accelerated_flux_vae(vae)

    # Single-tile case (<= 128x128 latent = <= 1024x1024 px): decode in one shot (~727 ms, 888 MB peak)!
    if h_lat <= 128 and w_lat <= 128:
        if accelerated:
            _ensure_vae_resident(vae, headroom_bytes=1200 << 20)
            with _kitchen_decoder_context(vae, use_fp16_conv=use_fp16_conv) as target_dtype:
                rgb = _decode_latent_patch_fast(vae, stitched_latent, target_dtype)
        else:
            rgb = vae.decode(stitched_latent).float().cpu().clamp(0.0, 1.0)
        if pbar_budget > 0:
            pbar.update(pbar_budget)
        return rgb

    # Multi-tile stitched canvas: single-pass Hanning decode with 96x96 latent tiles (~645 MB peak)!
    tile_h = min(_FAST_DECODE_TILE_LAT, h_lat)
    tile_w = min(_FAST_DECODE_TILE_LAT, w_lat)
    ov_h = min(_FAST_DECODE_OVERLAP_LAT, tile_h // 4)
    ov_w = min(_FAST_DECODE_OVERLAP_LAT, tile_w // 4)
    ys = tile_positions(h_lat, tile_h, max(1, tile_h - ov_h))
    xs = tile_positions(w_lat, tile_w, max(1, tile_w - ov_w))

    accumulator = torch.zeros((1, out_h, out_w, 3), dtype=torch.float32, device="cpu")
    weights = torch.zeros((1, out_h, out_w, 1), dtype=torch.float32, device="cpu")
    total_sub = len(ys) * len(xs)
    pbar_done = 0

    def _run_tiles(decode_patch_fn):
        nonlocal pbar_done
        for idx, (ri, ci) in enumerate(
            (r, c) for r in range(len(ys)) for c in range(len(xs))
        ):
            comfy.model_management.throw_exception_if_processing_interrupted()
            ty, tx = ys[ri], xs[ci]
            sub = stitched_latent[:, :, ty : ty + tile_h, tx : tx + tile_w]
            decoded_bhwc = decode_patch_fn(sub)
            win = boundary_aware_window(
                tile_h * 8,
                tile_w * 8,
                top=ri == 0,
                bottom=ri == len(ys) - 1,
                left=ci == 0,
                right=ci == len(xs) - 1,
                device="cpu",
            )[None, :, :, None]
            py, px = ty * 8, tx * 8
            accumulator[:, py : py + tile_h * 8, px : px + tile_w * 8, :] += decoded_bhwc[..., :3] * win
            weights[:, py : py + tile_h * 8, px : px + tile_w * 8, :] += win
            target_done = round((idx + 1) * pbar_budget / total_sub)
            if target_done > pbar_done:
                pbar.update(target_done - pbar_done)
                pbar_done = target_done

    if accelerated:
        _ensure_vae_resident(vae, headroom_bytes=1024 << 20)
        with _kitchen_decoder_context(vae, use_fp16_conv=use_fp16_conv) as target_dtype:
            _run_tiles(lambda sub: _decode_latent_patch_fast(vae, sub, target_dtype))
    else:
        _run_tiles(lambda sub: vae.decode(sub).float().cpu().clamp(0.0, 1.0))

    return (accumulator / weights.clamp_min(1e-6)).clamp_(0.0, 1.0)


def _upscale_single_image(
    model_patcher,
    vae,
    image_bhwc: torch.Tensor,
    upscale_factor: int,
    timestep: float,
    overlap: float,
    tile_batch_size: int,
    vae_decode_mode: str = "fast_latent_blend",
) -> torch.Tensor:
    """Upscale one ComfyUI IMAGE tensor ``[1, H, W, 3]`` in [0, 1] using 3-stage tiling."""
    dit = model_patcher.model.diffusion_model
    lat_tile = int(dit.baked_latent_size)
    tile_size = lat_tile * 8  # 1024 for baked_latent_size=128
    lq_tile = tile_size // upscale_factor

    # Align LQ tile coordinates so (pos * upscale_factor) % 8 == 0 for exact integer latent placement.
    latent_align = max(1, 8 // upscale_factor) if vae_decode_mode == "fast_latent_blend" else 1
    raw_stride = max(1, int(lq_tile * (1.0 - overlap)))
    stride = max(latent_align, (raw_stride // latent_align) * latent_align)

    # ComfyUI IMAGE is BHWC [0, 1]; convert to NCHW float32 on CPU for bicubic tiling.
    nchw = image_bhwc[..., :3].permute(0, 3, 1, 2).contiguous().float().cpu()
    padded, orig_h, orig_w = pad_to_min_tile(nchw, lq_tile, align=latent_align)
    tops = tile_positions(padded.shape[-2], lq_tile, stride)
    lefts = tile_positions(padded.shape[-1], lq_tile, stride)
    cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]
    num_tiles = len(cells)

    pbar = comfy.utils.ProgressBar(num_tiles * 3)

    # ---- Stage 1: Encode all tiles with FLUX.1 VAE loaded ONCE ----
    lq_latents_cpu = _encode_tiles(vae, padded, tops, lefts, cells, lq_tile, tile_size, pbar)

    # ---- Stage 2: Load DiT ONCE and run all tiles back-to-back ----
    load_device = model_patcher.load_device
    compute_dtype = model_patcher.model.get_dtype_inference()
    if compute_dtype is None:
        compute_dtype = torch.bfloat16

    memory_required = model_patcher.model.memory_required(
        [tile_batch_size, dit.in_visual_dim, lat_tile, lat_tile]
    )
    comfy.model_management.load_models_gpu([model_patcher], memory_required=memory_required)

    # Compute invocation-scoped 3D RoPE once for all tiles (never persisted on model).
    pt, ph, pw = dit.patch_size
    freqs_cis = build_rope_3d(
        1 // pt,
        lat_tile // ph,
        lat_tile // pw,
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

    # ---- Stage 3: Decode corrected tiles with FLUX.1 VAE resident ONCE ----
    out_h = padded.shape[-2] * upscale_factor
    out_w = padded.shape[-1] * upscale_factor

    if vae_decode_mode == "fast_latent_blend":
        lat_h = out_h // 8
        lat_w = out_w // 8
        lat_acc = torch.zeros((1, dit.out_visual_dim, lat_h, lat_w), dtype=torch.float32, device="cpu")
        lat_wgt = torch.zeros((1, 1, lat_h, lat_w), dtype=torch.float32, device="cpu")
        for (row, col), corr_latent in zip(cells, corrected_latents_cpu):
            top_lat = (tops[row] * upscale_factor) // 8
            left_lat = (lefts[col] * upscale_factor) // 8
            win_lat = boundary_aware_window(
                lat_tile,
                lat_tile,
                top=row == 0,
                bottom=row == len(tops) - 1,
                left=col == 0,
                right=col == len(lefts) - 1,
                device="cpu",
            )[None, None]
            lat_acc[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += (
                (corr_latent / VAE_SCALING_FACTOR) * win_lat
            )
            lat_wgt[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += win_lat
        stitched_raw = lat_acc / lat_wgt.clamp_min(1e-6)
        del lat_acc, lat_wgt, corrected_latents_cpu
        decoded_full = _decode_stitched_latent_single_pass(
            vae, stitched_raw, use_fp16_conv=True, pbar=pbar, pbar_budget=num_tiles
        )
        return decoded_full[:, : orig_h * upscale_factor, : orig_w * upscale_factor, :].clamp(0.0, 1.0).contiguous()

    # Exact per-tile pixel-space Hanning blend (fast_pixel_blend uses fp16_conv3d; exact_bf16_pixel_blend uses BF16)
    use_fp16_conv = vae_decode_mode == "fast_pixel_blend"
    accumulator = torch.zeros((1, out_h, out_w, 3), dtype=torch.float32, device="cpu")
    weights = torch.zeros((1, out_h, out_w, 1), dtype=torch.float32, device="cpu")
    accelerated = _is_accelerated_flux_vae(vae)

    def _accumulate_tiles(decode_fn):
        for (row, col), corr_latent in zip(cells, corrected_latents_cpu):
            comfy.model_management.throw_exception_if_processing_interrupted()
            decoded_bhwc = decode_fn(corr_latent / VAE_SCALING_FACTOR)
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

    if accelerated:
        _ensure_vae_resident(vae, headroom_bytes=1200 << 20)
        with _kitchen_decoder_context(vae, use_fp16_conv=use_fp16_conv) as target_dtype:
            _accumulate_tiles(lambda raw: _decode_latent_patch_fast(vae, raw, target_dtype))
    else:
        _accumulate_tiles(lambda raw: vae.decode(raw).float().cpu().clamp(0.0, 1.0))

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
    vae_decode_mode: str = "fast_latent_blend",
) -> torch.Tensor:
    """Upscale a batch of ComfyUI IMAGE tensors ``[B, H, W, 3]``."""
    if vae_decode_mode not in VAE_DECODE_MODES:
        raise ValueError(f"Unsupported vae_decode_mode {vae_decode_mode!r}; expected one of {VAE_DECODE_MODES}")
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
                vae_decode_mode=vae_decode_mode,
            )
        )
    return torch.cat(results, dim=0)
