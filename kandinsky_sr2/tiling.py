"""Boundary-aware Hanning tiling and batch-wide 3-stage runner for Kandinsky-ImageSR-2.0.

Stage 1: Load FLUX.1 VAE resident on GPU once -> exact encode all tiles across the batch -> CPU latents.
Stage 2: Load DiT once via ComfyUI model_management -> run all tiles across the batch -> Euler step.
Stage 3: Free DiT VRAM if needed -> load FLUX.1 VAE resident once -> decode via scoped
         comfy_cast_weights=True flags (preserving aimdo VBAR pins and never mutating weights).
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.quant_ops
import comfy.utils

from .model import (
    CREATIVITY_TIMESTEPS,
    DEFAULT_TIMESTEPS,
    UPSCALE_FACTORS,
    X1_ONLY_TIMESTEPS,
    KandinskyImageSR2Transformer,
    VAE_SCALING_FACTOR,
    build_rope_3d,
)

VAE_DECODE_MODES = (
    "fast_pixel_blend",
    "fast_latent_blend",
    "bf16_fused_pixel_blend",
    "exact_stock_pixel_blend",
)

# Backwards-compatible alias for saved workflows created before mode cleanup.
_VAE_DECODE_MODE_ALIASES = {
    "exact_bf16_pixel_blend": "exact_stock_pixel_blend",
}


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def even_tile_grid(length: int, max_tile: int, overlap: int) -> tuple[list[int], int]:
    """Fewest tiles of at most ``max_tile`` with at least ``overlap`` shared, spread evenly.

    Unlike ``tile_positions`` (whose last tile sits flush with the end and can overlap its
    neighbour by almost a whole tile), the tile length shrinks so every overlap is about equal.
    """
    if length <= max_tile:
        return [0], length
    count = math.ceil((length - overlap) / (max_tile - overlap))
    tile = math.ceil((length + (count - 1) * overlap) / count)
    return [round(i * (length - tile) / (count - 1)) for i in range(count)], tile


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


def _edge_flags(positions: list[int], idx: int, tile_len: int) -> tuple[bool, bool]:
    """Treat non-overlapping tile edges as flat boundaries so overlap=0 never creates zero-weight seams."""
    is_start_flat = (idx == 0) or (positions[idx] >= positions[idx - 1] + tile_len)
    is_end_flat = (idx == len(positions) - 1) or (positions[idx] + tile_len <= positions[idx + 1])
    return is_start_flat, is_end_flat


def resolve_timestep(
    upscale_factor: int,
    creativity: int,
    one_step_t_override: float | str,
    baked_timesteps: tuple[float, ...],
) -> float:
    override_val = 0.0
    if isinstance(one_step_t_override, str):
        cleaned = one_step_t_override.strip().lower()
        if cleaned and cleaned not in ("auto", "0", "0.0"):
            override_val = float(cleaned)
    elif one_step_t_override is not None:
        override_val = float(one_step_t_override)

    if override_val > 0.0:
        timestep = override_val
    else:
        values = CREATIVITY_TIMESTEPS.get(upscale_factor)
        if values is not None and 0 <= creativity < len(values):
            timestep = values[creativity]
        else:
            timestep = DEFAULT_TIMESTEPS.get(upscale_factor, 0.244)
    if not any(abs(timestep - v) <= 1e-6 for v in baked_timesteps):
        if any(abs(timestep - v) <= 1e-6 for v in X1_ONLY_TIMESTEPS):
            raise ValueError(
                f"Timestep {timestep} (x{upscale_factor}, creativity {creativity}) needs the 26-timestep "
                "checkpoint release with x1 support; this checkpoint only bakes "
                f"{len(baked_timesteps)} timesteps. Re-download the updated checkpoint, or pick "
                "creativity 5-8 for x1."
            )
        raise ValueError(
            f"Requested timestep {timestep} is not in baked_timesteps: {list(baked_timesteps)}"
        )
    return timestep


def _validate_model_and_vae(model_patcher, vae) -> KandinskyImageSR2Transformer:
    model = getattr(model_patcher, "model", None)
    dit = getattr(model, "diffusion_model", None)
    if not isinstance(dit, KandinskyImageSR2Transformer):
        got = type(dit).__name__ if dit is not None else type(model_patcher).__name__
        raise TypeError(
            f"KandinskyImageSR2Upscale requires a model loaded by KandinskyImageSR2Loader, got {got}."
        )

    # Validate real ComfyUI VAEs (mock/synthetic test VAEs without latent_channels pass through).
    latent_channels = getattr(vae, "latent_channels", None)
    if latent_channels is not None and int(latent_channels) != dit.in_visual_dim:
        raise ValueError(
            f"Kandinsky-ImageSR-2.0 requires the 16-channel FLUX.1 VAE (ae.safetensors), "
            f"got VAE with latent_channels={latent_channels}."
        )
    downscale = getattr(vae, "downscale_ratio", None)
    if downscale is not None and downscale != 8:
        raise ValueError(
            f"Kandinsky-ImageSR-2.0 requires an 8x FLUX.1 VAE (ae.safetensors), "
            f"got downscale_ratio={downscale}."
        )
    upscale = getattr(vae, "upscale_ratio", None)
    if upscale is not None and upscale != 8:
        raise ValueError(
            f"Kandinsky-ImageSR-2.0 requires an 8x FLUX.1 VAE (ae.safetensors), "
            f"got upscale_ratio={upscale}."
        )

    fsm = getattr(vae, "first_stage_model", None)
    if fsm is not None:
        if getattr(fsm, "bn", None) is not None:
            raise ValueError(
                "FLUX.2 batch-normalized VAEs are incompatible with Kandinsky-ImageSR-2.0; "
                "use the FLUX.1 VAE (ae.safetensors)."
            )
        pqc = getattr(fsm, "post_quant_conv", None)
        if pqc is not None and any(True for _ in pqc.parameters()):
            raise ValueError(
                "Detected a VAE with a learned post_quant_conv (e.g. SD3 AutoencoderKL). "
                "Kandinsky-ImageSR-2.0 requires the standard FLUX.1 VAE (ae.safetensors)."
            )
    return dit


def _cuda_ctx(device):
    if isinstance(device, torch.device) and device.type == "cuda":
        ctx_fn = getattr(comfy.model_management, "cuda_device_context", None)
        if callable(ctx_fn):
            return ctx_fn(device)
    return nullcontext()


def _has_kitchen_vae_ops() -> bool:
    ck = getattr(comfy.quant_ops, "ck", None) if getattr(comfy.quant_ops, "_CK_AVAILABLE", False) else None
    return (
        ck is not None
        and hasattr(ck, "group_norm_silu_pad3d")
        and hasattr(ck, "group_norm_stats3d")
        and hasattr(ck, "fp16_conv3d")
    )


def _supports_kitchen_fp16_conv3d(device: torch.device) -> bool:
    """True when ``device`` supports comfy-kitchen's SM80+ CUTLASS fp16_conv3d kernel."""
    return (
        isinstance(device, torch.device)
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device) >= (8, 0)
    )


def _is_accelerated_flux_vae(vae) -> bool:
    """True when ``vae`` is a ComfyUI FLUX.1 AutoencodingEngine on CUDA supporting comfy_cast_weights."""
    fsm = getattr(vae, "first_stage_model", None)
    patcher = getattr(vae, "patcher", None)
    device = getattr(vae, "device", None)
    if fsm is None or patcher is None or device is None:
        return False
    if not isinstance(device, torch.device) or device.type != "cuda":
        return False
    dec = getattr(fsm, "decoder", None)
    enc = getattr(fsm, "encoder", None)
    if dec is None or enc is None or not hasattr(fsm, "encode") or not hasattr(fsm, "decode"):
        return False
    dec_conv_in = getattr(dec, "conv_in", None)
    enc_conv_in = getattr(enc, "conv_in", None)
    return (
        hasattr(dec, "fused_norm")
        and hasattr(dec_conv_in, "comfy_cast_weights")
        and hasattr(enc_conv_in, "comfy_cast_weights")
    )


@contextmanager
def _scoped_vae_flags(
    modules: list[nn.Module],
    *,
    fused_norm: bool | None = None,
    cast_weights: bool = True,
):
    """Temporarily set comfy_cast_weights/fused_norm on original VAE modules and always restore them.

    Preserves exact Python module object identity so ComfyUI's aimdo dynamic-VRAM VBAR pins
    (``_pins``, ``_v_signature``, ``HostBuffer``) hit cleanly instead of duplicating pinned buffers,
    while never calling ``.to()`` or mutating any parameter weight storage.
    """
    saved_cast: list[tuple[nn.Module, bool, bool]] = []
    saved_fused: list[tuple[nn.Module, bool]] = []
    seen: set[int] = set()

    try:
        for root in modules:
            if root is None:
                continue
            for mod in root.modules():
                mid = id(mod)
                if mid in seen:
                    continue
                seen.add(mid)
                if cast_weights and hasattr(mod, "comfy_cast_weights"):
                    in_dict = "comfy_cast_weights" in mod.__dict__
                    prev_cast = bool(mod.__dict__["comfy_cast_weights"]) if in_dict else bool(mod.comfy_cast_weights)
                    saved_cast.append((mod, in_dict, prev_cast))
                    mod.comfy_cast_weights = True
                if fused_norm is not None and hasattr(mod, "fused_norm"):
                    saved_fused.append((mod, bool(mod.fused_norm)))
                    if fused_norm and hasattr(mod, "with_conv") and not getattr(mod, "with_conv"):
                        mod.fused_norm = False
                    else:
                        mod.fused_norm = fused_norm
        yield
    finally:
        for mod, prev_fused in saved_fused:
            mod.fused_norm = prev_fused
        for mod, in_dict, prev_cast in saved_cast:
            if in_dict:
                mod.comfy_cast_weights = prev_cast
            else:
                mod.__dict__.pop("comfy_cast_weights", None)


def _ensure_vae_resident(vae, headroom_bytes: int = 1536 << 20) -> None:
    """Ensure the FLUX.1 VAE is fully resident on GPU with headroom, evicting larger models if needed."""
    device = vae.device
    free_mem = comfy.model_management.get_free_memory(device)
    needed = headroom_bytes + int(vae.patcher.model_size())
    if free_mem < needed:
        comfy.model_management.free_memory(needed, device, keep_loaded=[vae.patcher])
        comfy.model_management.soft_empty_cache()
    comfy.model_management.load_models_gpu([vae.patcher], force_full_load=True)


def _resolve_vae_safe_dtype(vae) -> torch.dtype:
    dt = getattr(vae, "vae_dtype", torch.bfloat16)
    if dt in (torch.bfloat16, torch.float16, torch.float32):
        return dt
    return torch.bfloat16


def _resolve_bf16_or_fp32(device: torch.device) -> torch.dtype:
    if comfy.model_management.should_use_bf16(device=device):
        return torch.bfloat16
    return torch.float32


@contextmanager
def _scoped_fp16_accumulation(value: bool | None):
    """Set ``allow_fp16_accumulation`` for one VAE pass (``None`` leaves it alone) and always restore it."""
    flags = torch.backends.cuda.matmul
    if value is None or not hasattr(flags, "allow_fp16_accumulation"):
        yield
        return
    previous = flags.allow_fp16_accumulation
    flags.allow_fp16_accumulation = value
    try:
        yield
    finally:
        flags.allow_fp16_accumulation = previous


@contextmanager
def _decoder_view_context(vae, *, use_fused_norm: bool, use_fp16_conv: bool):
    """Yield ``(first_stage_model, target_dtype)`` with scoped cast/fused_norm flags; never mutates weights."""
    fsm = vae.first_stage_model
    effective_fused = bool(use_fused_norm and _has_kitchen_vae_ops())
    can_fp16_conv = _supports_kitchen_fp16_conv3d(vae.device)
    effective_fp16_conv = bool(use_fp16_conv and effective_fused and can_fp16_conv)
    if effective_fp16_conv:
        target_dtype = torch.float16
    elif effective_fused:
        target_dtype = getattr(vae, "vae_dtype", torch.bfloat16)
        if target_dtype not in (torch.bfloat16, torch.float16):
            target_dtype = _resolve_bf16_or_fp32(vae.device)
            if target_dtype == torch.float32:
                effective_fused = False
    else:
        target_dtype = _resolve_vae_safe_dtype(vae)

    fp16_acc = True if effective_fp16_conv else (None if can_fp16_conv else False)
    pqc = getattr(fsm, "post_quant_conv", None)
    with _scoped_vae_flags([fsm.decoder], fused_norm=effective_fused, cast_weights=True), _scoped_vae_flags(
        [pqc] if pqc is not None else [], fused_norm=None, cast_weights=True
    ), _scoped_fp16_accumulation(fp16_acc):
        yield fsm, target_dtype


def _decode_latent_patch_view(
    decode_view: nn.Module,
    device: torch.device,
    latent_nchw: torch.Tensor,
    target_dtype: torch.dtype,
    fallback_dtype: torch.dtype,
) -> torch.Tensor:
    """Decode one raw unscaled latent ``[1, 16, h, w]`` -> BHWC float32 [0, 1] on ``device`` or CPU."""
    z_in = latent_nchw.to(device=device, dtype=target_dtype)
    out = decode_view.decode(z_in)
    if target_dtype == torch.float16 and not bool(torch.isfinite(out).all()):
        # Safe retry in BF16/FP32 via per-call cast_weights; original VAE parameters are never touched.
        del out, z_in
        if device.type == "cuda":
            torch.cuda.empty_cache()
        with _scoped_fp16_accumulation(False):
            out = decode_view.decode(latent_nchw.to(device=device, dtype=fallback_dtype))
    rgb = out.float().clamp_(-1.0, 1.0).add_(1.0).mul_(0.5).movedim(1, -1).contiguous()
    del out
    return rgb


def _decode_tile_grid(
    device: torch.device, h_lat: int, w_lat: int, fused: bool
) -> tuple[list[int], int, list[int], int]:
    """Pick latent decode tiles ``(ys, tile_h, xs, tile_w)``: the least total area that free VRAM allows.

    Decode time follows the total tile area, so the less overlap is decoded twice, the faster it is.
    """
    free_bytes = comfy.model_management.get_free_memory(device) if device.type == "cuda" else 0
    overlap = 16
    if free_bytes >= (12 << 30):
        budget = 256 * 256
    elif free_bytes >= (7 << 30):
        budget = 192 * 192
    elif free_bytes >= (3584 << 20):
        budget = 128 * 128
    else:
        # The fused decoder is lean enough for a larger tile.
        budget = 112 * 128 if fused and free_bytes >= (1000 << 20) else 96 * 96
        overlap = 12
    if h_lat * w_lat <= budget:
        return [0], h_lat, [0], w_lat

    def options(length: int) -> list[tuple[int, int]]:
        found = [(1, length)]
        while (tile := math.ceil((length + len(found) * overlap) / (len(found) + 1))) >= 48:
            found.append((len(found) + 1, tile))
        return found

    _, tile_h, tile_w = min(
        (rows * cols * th * tw, th, tw)
        for rows, th in options(h_lat)
        for cols, tw in options(w_lat)
        if th * tw <= budget
    )
    ys, tile_h = even_tile_grid(h_lat, tile_h, overlap)
    xs, tile_w = even_tile_grid(w_lat, tile_w, overlap)
    return ys, tile_h, xs, tile_w


def _choose_blend_device(device: torch.device, num_elements: int) -> torch.device:
    """Blend on GPU when accumulator+weights fit comfortably in free VRAM; otherwise use CPU."""
    if device.type != "cuda":
        return torch.device("cpu")
    # FP32 accumulator + weights (~4 bytes/elem with 1.33x overhead for weight channel).
    needed_bytes = int(num_elements * 4 * 1.4)
    free_bytes = comfy.model_management.get_free_memory(device)
    if needed_bytes <= (1 << 30) and needed_bytes <= int(free_bytes * 0.2):
        return device
    return torch.device("cpu")


def _get_cached_window(
    cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor],
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: torch.device,
    spatial_rank: str,
) -> torch.Tensor:
    key = (height, width, top, bottom, left, right)
    win = cache.get(key)
    if win is None:
        raw = boundary_aware_window(
            height, width, top=top, bottom=bottom, left=left, right=right, device=device
        )
        win = raw[None, None] if spatial_rank == "nchw" else raw[None, :, :, None]
        cache[key] = win
    return win


def _fp16_encoder_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Full single-head attention over ``[B, C, H, W]`` in row slices on comfy-kitchen's FP16 GEMM.

    Encoder only: the decoder's attention scores overflow FP16.
    """
    batch, channels, height, width = q.shape
    q, k, v = (t.reshape(batch, channels, -1).transpose(1, 2).contiguous() for t in (q, k, v))
    q = q * channels**-0.5
    out = torch.empty_like(q)
    for b in range(batch):
        for start in range(0, height * width, 1024):
            rows = slice(start, start + 1024)
            scores = comfy.quant_ops.ck.fp16_linear(q[b, rows], k[b])
            torch.mm(torch.softmax(scores, dim=-1), v[b], out=out[b, rows])
    return out.transpose(1, 2).reshape(batch, channels, height, width)


@contextmanager
def _scoped_encoder_attention(encoder: nn.Module, enabled: bool):
    """Swap the encoder's mid-block attention for the FP16 one and always restore it."""
    block = getattr(getattr(encoder, "mid", None), "attn_1", None)
    if not enabled or not hasattr(block, "optimized_attention") or not hasattr(comfy.quant_ops.ck, "fp16_linear"):
        yield
        return
    previous = block.optimized_attention

    def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return (_fp16_encoder_attention if q.dtype == torch.float16 else previous)(q, k, v)

    block.optimized_attention = attention
    try:
        yield
    finally:
        block.optimized_attention = previous


@contextmanager
def _encoder_view(vae):
    """Yield ``encode(pixels_nchw [0, 1]) -> scaled CPU FP32 latent`` with resident non-mutating VAE flags."""
    if not _is_accelerated_flux_vae(vae):
        def encode_stock(pixels: torch.Tensor) -> torch.Tensor:
            raw_latent = vae.encode(pixels.permute(0, 2, 3, 1).contiguous())
            return (raw_latent.float() * VAE_SCALING_FACTOR).cpu()

        yield encode_stock
        return

    # Fused GroupNorm+SiLU encoder: faster and needs less headroom, so the DiT can stay resident on
    # small cards. FP16 reaches the compiled convolution (SM80+); a VAE the user set to FP32 stays in FP32.
    fused = _has_kitchen_vae_ops()
    with _cuda_ctx(vae.device):
        _ensure_vae_resident(vae, headroom_bytes=(1100 << 20) if fused else (1600 << 20))
        enc_dtype = _resolve_vae_safe_dtype(vae)
        fallback_dtype = _resolve_bf16_or_fp32(vae.device)
    fp16_conv = fused and enc_dtype != torch.float32 and _supports_kitchen_fp16_conv3d(vae.device)
    if fp16_conv:
        enc_dtype = torch.float16
    fsm = vae.first_stage_model
    qc = getattr(fsm, "quant_conv", None)

    def encode_accelerated(pixels: torch.Tensor) -> torch.Tensor:
        x_in = (pixels * 2.0 - 1.0).to(device=vae.device)
        raw_latent = fsm.encode(x_in.to(dtype=enc_dtype))
        if enc_dtype == torch.float16 and not bool(torch.isfinite(raw_latent).all()):
            with _scoped_fp16_accumulation(False):
                raw_latent = fsm.encode(x_in.to(dtype=fallback_dtype))
        return raw_latent.float().mul_(VAE_SCALING_FACTOR).cpu()

    # Scoped flags on the original modules preserve module identity for aimdo.
    with _cuda_ctx(vae.device), _scoped_vae_flags(
        [fsm.encoder], fused_norm=fused, cast_weights=True
    ), _scoped_vae_flags([qc] if qc is not None else [], fused_norm=None, cast_weights=True), (
        _scoped_fp16_accumulation(True if fp16_conv else None)
    ), _scoped_encoder_attention(fsm.encoder, fp16_conv):
        yield encode_accelerated


def _encode_batch_tiles(
    vae,
    plans: list[dict],
    tile_size: int,
    pbar,
) -> list[list[torch.Tensor]]:
    """Stage 1: Encode all tiles for all images in the batch with resident non-mutating VAE flags."""
    all_latents: list[list[torch.Tensor]] = []
    with _encoder_view(vae) as encode:
        for plan in plans:
            padded_nchw = plan["padded_nchw"]
            tops = plan["tops"]
            lefts = plan["lefts"]
            cells = plan["cells"]
            lq_tile = plan["lq_tile"]
            img_latents: list[torch.Tensor] = []

            for row, col in cells:
                comfy.model_management.throw_exception_if_processing_interrupted()
                top, left = tops[row], lefts[col]
                lq_crop = padded_nchw[:, :, top : top + lq_tile, left : left + lq_tile]
                if lq_tile == tile_size:
                    # x1 native-resolution enhancement: upstream skips the resampler entirely.
                    tile_hr = lq_crop.clamp(0.0, 1.0)
                else:
                    tile_hr = F.interpolate(
                        lq_crop, size=(tile_size, tile_size), mode="bicubic", align_corners=False
                    ).clamp(0.0, 1.0)
                img_latents.append(encode(tile_hr))
                pbar.update(1)
            all_latents.append(img_latents)
    return all_latents


def _run_dit_stage_batch(
    model_patcher,
    dit: KandinskyImageSR2Transformer,
    all_lq_latents: list[list[torch.Tensor]],
    timestep: float,
    tile_batch_size: int,
    pbar,
) -> list[list[torch.Tensor]]:
    """Stage 2: Load DiT once for the entire batch and process all tiles back-to-back.

    Every latent must share one spatial size: baked 128x128 tiles, or Flash whole-image latents
    (one ComfyUI IMAGE batch has a single resolution).
    """
    load_device = model_patcher.load_device
    compute_dtype = model_patcher.model.get_dtype_inference()
    if compute_dtype is None:
        compute_dtype = _resolve_bf16_or_fp32(load_device)

    flat_latents: list[torch.Tensor] = []
    image_counts: list[int] = []
    for img_latents in all_lq_latents:
        image_counts.append(len(img_latents))
        flat_latents.extend(img_latents)
    if not flat_latents:
        return [[] for _ in all_lq_latents]

    lat_h, lat_w = (int(v) for v in flat_latents[0].shape[-2:])
    if any(tuple(lat.shape[-2:]) != (lat_h, lat_w) for lat in flat_latents):
        raise ValueError("All latents in one Kandinsky-ImageSR-2.0 DiT stage must share a spatial size")
    memory_required = model_patcher.model.memory_required(
        [tile_batch_size, dit.in_visual_dim, lat_h, lat_w]
    )

    flat_corrected: list[torch.Tensor] = []
    with _cuda_ctx(load_device):
        comfy.model_management.load_models_gpu([model_patcher], memory_required=memory_required)

        pt, ph, pw = dit.patch_size
        freqs_cis = build_rope_3d(
            1 // pt,
            lat_h // ph,
            lat_w // pw,
            axes_dims=dit.axes_dims,
            scale_factor=dit.scale_factor,
            device=load_device,
        )
        timestep_index = dit.resolve_timestep_index(timestep)
        transformer_options = dict(model_patcher.model_options.get("transformer_options", {}))

        active_dtype = compute_dtype
        for start in range(0, len(flat_latents), tile_batch_size):
            comfy.model_management.throw_exception_if_processing_interrupted()
            batch_slice = flat_latents[start : start + tile_batch_size]
            lq_batch = torch.cat(batch_slice, dim=0)
            cur_bsz = lq_batch.shape[0]
            t_idx = torch.full((cur_bsz,), timestep_index, device=load_device, dtype=torch.long)

            x_in = lq_batch.to(device=load_device, dtype=active_dtype)
            pred = dit(x_in, t_idx, freqs_cis=freqs_cis, transformer_options=transformer_options)

            if active_dtype == torch.float16 and not bool(torch.isfinite(pred).all()):
                # Guard against FP16 overflow in 50-block BF16-trained DiT; retry in BF16/FP32.
                fallback_dt = _resolve_bf16_or_fp32(load_device)
                logging.warning(
                    "KandinskyImageSR2: non-finite DiT output in float16; retrying batch in %s",
                    fallback_dt,
                )
                del pred, x_in
                if load_device.type == "cuda":
                    torch.cuda.empty_cache()
                active_dtype = fallback_dt
                x_in = lq_batch.to(device=load_device, dtype=active_dtype)
                pred = dit(x_in, t_idx, freqs_cis=freqs_cis, transformer_options=transformer_options)

            corrected = lq_batch - timestep * pred.float().cpu()
            for k in range(cur_bsz):
                flat_corrected.append(corrected[k : k + 1].contiguous())
            del x_in, pred, corrected
            pbar.update(cur_bsz)

        del freqs_cis

    grouped: list[list[torch.Tensor]] = []
    offset = 0
    for count in image_counts:
        grouped.append(flat_corrected[offset : offset + count])
        offset += count
    return grouped


def _decode_stitched_latent_single_pass(
    vae,
    stitched_latent: torch.Tensor,
    decode_view: nn.Module | None,
    target_dtype: torch.dtype,
    fallback_dtype: torch.dtype,
    pbar,
    pbar_budget: int,
) -> torch.Tensor:
    """Decode one stitched raw latent ``[1, 16, H_lat, W_lat]`` in a VRAM-adaptive single pass."""
    _, _, h_lat, w_lat = stitched_latent.shape
    out_h, out_w = h_lat * 8, w_lat * 8
    device = getattr(vae, "device", torch.device("cpu"))

    if decode_view is None and getattr(vae, "patcher", None) is not None:
        # A stock ComfyUI VAE (e.g. TAEF1) sizes its own decode and falls back to tiled decode on OOM.
        ys, tile_h, xs, tile_w = [0], h_lat, [0], w_lat
    else:
        fused = bool(getattr(getattr(decode_view, "decoder", None), "fused_norm", False))
        ys, tile_h, xs, tile_w = _decode_tile_grid(device, h_lat, w_lat, fused)
    if len(ys) == 1 and len(xs) == 1:
        if decode_view is not None:
            rgb = _decode_latent_patch_view(
                decode_view, device, stitched_latent, target_dtype, fallback_dtype
            ).cpu()
        else:
            rgb = vae.decode(stitched_latent.cpu()).float().cpu().clamp(0.0, 1.0)
        if pbar_budget > 0:
            pbar.update(pbar_budget)
        return rgb

    blend_dev = _choose_blend_device(device if decode_view is not None else torch.device("cpu"), out_h * out_w * 3)
    accumulator = torch.zeros((1, out_h, out_w, 3), dtype=torch.float32, device=blend_dev)
    weights = torch.zeros((1, out_h, out_w, 1), dtype=torch.float32, device=blend_dev)
    win_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}

    total_sub = len(ys) * len(xs)
    pbar_done = 0

    for idx, (ri, ci) in enumerate((r, c) for r in range(len(ys)) for c in range(len(xs))):
        comfy.model_management.throw_exception_if_processing_interrupted()
        ty, tx = ys[ri], xs[ci]
        sub = stitched_latent[:, :, ty : ty + tile_h, tx : tx + tile_w]
        if decode_view is not None:
            decoded_bhwc = _decode_latent_patch_view(
                decode_view, device, sub, target_dtype, fallback_dtype
            )
            if decoded_bhwc.device != blend_dev:
                decoded_bhwc = decoded_bhwc.to(device=blend_dev)
        else:
            decoded_bhwc = vae.decode(sub.cpu()).float().to(device=blend_dev).clamp_(0.0, 1.0)

        top_flat, bottom_flat = _edge_flags(ys, ri, tile_h)
        left_flat, right_flat = _edge_flags(xs, ci, tile_w)
        win = _get_cached_window(
            win_cache,
            tile_h * 8,
            tile_w * 8,
            top=top_flat,
            bottom=bottom_flat,
            left=left_flat,
            right=right_flat,
            device=blend_dev,
            spatial_rank="bhwc",
        )
        py, px = ty * 8, tx * 8
        accumulator[:, py : py + tile_h * 8, px : px + tile_w * 8, :] += decoded_bhwc[..., :3] * win
        weights[:, py : py + tile_h * 8, px : px + tile_w * 8, :] += win
        target_done = round((idx + 1) * pbar_budget / total_sub)
        if target_done > pbar_done:
            pbar.update(target_done - pbar_done)
            pbar_done = target_done

    out = (accumulator / weights.clamp_min(1e-6)).clamp_(0.0, 1.0).cpu()
    del accumulator, weights, win_cache
    return out


def _decode_batch_tiles(
    vae,
    dit: KandinskyImageSR2Transformer,
    plans: list[dict],
    all_corrected: list[list[torch.Tensor]],
    upscale_factor: int,
    tile_size: int,
    vae_decode_mode: str,
    pbar,
) -> list[torch.Tensor]:
    """Stage 3: Decode all images in the batch with a single resident non-mutating VAE context."""
    accelerated = _is_accelerated_flux_vae(vae)
    use_fused_norm = vae_decode_mode in ("fast_pixel_blend", "fast_latent_blend", "bf16_fused_pixel_blend")
    use_fp16_conv = vae_decode_mode in ("fast_pixel_blend", "fast_latent_blend")
    lat_tile = int(dit.baked_latent_size)

    def _run_with_view(decode_view: nn.Module | None, target_dtype: torch.dtype, fallback_dtype: torch.dtype):
        outputs: list[torch.Tensor] = []
        device = getattr(vae, "device", torch.device("cpu"))
        for plan, corrected_latents_cpu in zip(plans, all_corrected):
            tops = plan["tops"]
            lefts = plan["lefts"]
            cells = plan["cells"]
            lq_tile = plan["lq_tile"]
            orig_h = plan["orig_h"]
            orig_w = plan["orig_w"]
            out_h = plan["padded_h"] * upscale_factor
            out_w = plan["padded_w"] * upscale_factor

            if vae_decode_mode == "fast_latent_blend":
                lat_h = out_h // 8
                lat_w = out_w // 8
                lat_blend_dev = _choose_blend_device(
                    device if decode_view is not None else torch.device("cpu"),
                    dit.out_visual_dim * lat_h * lat_w,
                )
                lat_acc = torch.zeros(
                    (1, dit.out_visual_dim, lat_h, lat_w), dtype=torch.float32, device=lat_blend_dev
                )
                lat_wgt = torch.zeros((1, 1, lat_h, lat_w), dtype=torch.float32, device=lat_blend_dev)
                lat_win_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}

                for (row, col), corr_latent in zip(cells, corrected_latents_cpu):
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
                        device=lat_blend_dev,
                        spatial_rank="nchw",
                    )
                    corr_dev = corr_latent.to(device=lat_blend_dev) / VAE_SCALING_FACTOR
                    lat_acc[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += (
                        corr_dev * win_lat
                    )
                    lat_wgt[:, :, top_lat : top_lat + lat_tile, left_lat : left_lat + lat_tile] += win_lat

                stitched_raw = lat_acc / lat_wgt.clamp_min(1e-6)
                del lat_acc, lat_wgt, lat_win_cache
                decoded_full = _decode_stitched_latent_single_pass(
                    vae,
                    stitched_raw,
                    decode_view,
                    target_dtype,
                    fallback_dtype,
                    pbar=pbar,
                    pbar_budget=len(cells),
                )
                del stitched_raw
                outputs.append(
                    decoded_full[:, : orig_h * upscale_factor, : orig_w * upscale_factor, :]
                    .clamp(0.0, 1.0)
                    .contiguous()
                )
                continue

            blend_dev = _choose_blend_device(
                device if decode_view is not None else torch.device("cpu"), out_h * out_w * 3
            )
            accumulator = torch.zeros((1, out_h, out_w, 3), dtype=torch.float32, device=blend_dev)
            weights = torch.zeros((1, out_h, out_w, 1), dtype=torch.float32, device=blend_dev)
            win_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}

            for (row, col), corr_latent in zip(cells, corrected_latents_cpu):
                comfy.model_management.throw_exception_if_processing_interrupted()
                raw = corr_latent / VAE_SCALING_FACTOR
                if decode_view is not None:
                    decoded_bhwc = _decode_latent_patch_view(
                        decode_view, device, raw, target_dtype, fallback_dtype
                    )
                    if decoded_bhwc.device != blend_dev:
                        decoded_bhwc = decoded_bhwc.to(device=blend_dev)
                else:
                    decoded_bhwc = vae.decode(raw).float().to(device=blend_dev).clamp_(0.0, 1.0)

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
                accumulator[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += (
                    decoded_bhwc[..., :3] * window
                )
                weights[:, top_hr : top_hr + tile_size, left_hr : left_hr + tile_size, :] += window
                pbar.update(1)

            blended = (accumulator / weights.clamp_min(1e-6))[
                :, : orig_h * upscale_factor, : orig_w * upscale_factor, :
            ].clamp(0.0, 1.0).cpu().contiguous()
            del accumulator, weights, win_cache
            outputs.append(blended)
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


# Flash runs one shared latent per image. Pad to 31 patches (31 * 16 px) so the full
# neighborhood fits, and to a 16 px multiple so the 2x2 patch grid divides evenly.
FLASH_MIN_SIDE = 496
FLASH_ALIGN = 16


def flash_vae_grid(length: int, side: int, overlap: float) -> tuple[list[int], int]:
    """Evenly spread VAE tile starts and a shared tile length, both multiples of 16 px (upstream Flash)."""
    if length <= side:
        return [0], length
    count = 1 + math.ceil((length - side) / (side * (1 - overlap)))
    tile = min(side, math.ceil((length + (count - 1) * side * overlap) / count / FLASH_ALIGN) * FLASH_ALIGN)
    starts = [round(i * (length - tile) / (count - 1) / FLASH_ALIGN) * FLASH_ALIGN for i in range(count)]
    return starts, tile


def wavelet_color_fix(sr: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Replace the low frequencies of ``sr`` with those of ``ref`` (NCHW, [0, 1]).

    Five levels of the undecimated binomial filter telescope to one low-pass of the difference.
    """
    kernel = sr.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(kernel, kernel)[None, None].repeat(sr.shape[1], 1, 1, 1)
    delta = ref - sr
    for r in (1, 2, 4, 8, 16):
        delta = F.conv2d(F.pad(delta, (r,) * 4, mode="replicate"), kernel, dilation=r, groups=sr.shape[1])
    return (sr + delta).clamp_(0.0, 1.0)


def _flash_reference(image_nchw: torch.Tensor, upscale_factor: int) -> torch.Tensor:
    if upscale_factor == 1:
        return image_nchw.clamp(0.0, 1.0)
    return F.interpolate(
        image_nchw, scale_factor=upscale_factor, mode="bicubic", align_corners=False
    ).clamp_(0.0, 1.0)


def _flash_pad(ref: torch.Tensor) -> torch.Tensor:
    height, width = ref.shape[-2:]
    pad_w = max(FLASH_MIN_SIDE - width, (-width) % FLASH_ALIGN)
    pad_h = max(FLASH_MIN_SIDE - height, (-height) % FLASH_ALIGN)
    if pad_h == 0 and pad_w == 0:
        return ref
    return F.pad(ref, (0, pad_w, 0, pad_h), mode="replicate")


def _encode_flash_latents(
    vae,
    images: torch.Tensor,
    upscale_factor: int,
    tile_size: int,
    overlap: float,
    pbar,
) -> list[torch.Tensor]:
    """Stage 1 (Flash): encode each upsampled image into one blended scaled latent on the CPU."""
    latents: list[torch.Tensor] = []
    with _encoder_view(vae) as encode:
        for idx in range(images.shape[0]):
            nchw = images[idx : idx + 1, ..., :3].permute(0, 3, 1, 2).contiguous().float()
            up_dev = _choose_blend_device(
                getattr(vae, "device", torch.device("cpu")), nchw.numel() * upscale_factor**2
            )
            padded = _flash_pad(_flash_reference(nchw.to(device=up_dev), upscale_factor))
            height, width = padded.shape[-2:]
            ys, tile_h = flash_vae_grid(height, tile_size, overlap)
            xs, tile_w = flash_vae_grid(width, tile_size, overlap)
            if len(ys) == 1 and len(xs) == 1:
                latents.append(encode(padded))
            else:
                acc = None
                weights = torch.zeros((1, 1, height // 8, width // 8), dtype=torch.float32)
                win_cache: dict[tuple[int, int, bool, bool, bool, bool], torch.Tensor] = {}
                for ri, y in enumerate(ys):
                    for ci, x in enumerate(xs):
                        comfy.model_management.throw_exception_if_processing_interrupted()
                        tile = encode(padded[:, :, y : y + tile_h, x : x + tile_w])
                        top_flat, bottom_flat = _edge_flags(ys, ri, tile_h)
                        left_flat, right_flat = _edge_flags(xs, ci, tile_w)
                        win = _get_cached_window(
                            win_cache,
                            tile_h // 8,
                            tile_w // 8,
                            top=top_flat,
                            bottom=bottom_flat,
                            left=left_flat,
                            right=right_flat,
                            device=torch.device("cpu"),
                            spatial_rank="nchw",
                        )
                        rows = slice(y // 8, (y + tile_h) // 8)
                        cols = slice(x // 8, (x + tile_w) // 8)
                        if acc is None:
                            acc = tile.new_zeros((1, tile.shape[1], height // 8, width // 8))
                        acc[:, :, rows, cols] += tile * win
                        weights[:, :, rows, cols] += win
                latents.append(acc.div_(weights.clamp_min_(1e-8)))
            pbar.update(1)
    return latents


def _decode_flash_images(
    vae,
    images: torch.Tensor,
    corrected: list[torch.Tensor],
    upscale_factor: int,
    vae_decode_mode: str,
    pbar,
) -> list[torch.Tensor]:
    """Stage 3 (Flash): decode each corrected latent, crop, then wavelet color-fix against the bicubic input."""
    accelerated = _is_accelerated_flux_vae(vae)
    use_fused_norm = vae_decode_mode in ("fast_pixel_blend", "fast_latent_blend", "bf16_fused_pixel_blend")
    use_fp16_conv = vae_decode_mode in ("fast_pixel_blend", "fast_latent_blend")

    def _run(decode_view: nn.Module | None, target_dtype: torch.dtype, fallback_dtype: torch.dtype):
        outputs: list[torch.Tensor] = []
        device = getattr(vae, "device", torch.device("cpu"))
        for idx, latent in enumerate(corrected):
            decoded = _decode_stitched_latent_single_pass(
                vae, latent / VAE_SCALING_FACTOR, decode_view, target_dtype, fallback_dtype, pbar=pbar, pbar_budget=1
            )
            nchw = images[idx : idx + 1, ..., :3].permute(0, 3, 1, 2).contiguous().float()
            # On the VAE's GPU for any VAE (TAEF1 included) when it fits; CPU otherwise.
            fix_dev = _choose_blend_device(device, 4 * nchw.numel() * upscale_factor**2)
            ref = _flash_reference(nchw.to(device=fix_dev), upscale_factor)
            height, width = ref.shape[-2:]
            sr = decoded[:, :height, :width, :3].permute(0, 3, 1, 2)
            fixed = wavelet_color_fix(sr.to(device=fix_dev), ref)
            outputs.append(fixed.permute(0, 2, 3, 1).cpu().contiguous())
            del decoded, sr, ref, fixed
        return outputs

    if accelerated:
        with _cuda_ctx(vae.device):
            _ensure_vae_resident(vae, headroom_bytes=1200 << 20)
            fallback_dtype = _resolve_bf16_or_fp32(vae.device)
            with _decoder_view_context(
                vae, use_fused_norm=use_fused_norm, use_fp16_conv=use_fp16_conv
            ) as (decode_view, target_dtype):
                return _run(decode_view, target_dtype, fallback_dtype)
    return _run(None, torch.float32, torch.float32)


def _upscale_images_flash(
    model_patcher,
    dit: KandinskyImageSR2Transformer,
    vae,
    images: torch.Tensor,
    upscale_factor: int,
    timestep: float,
    overlap: float,
    tile_batch_size: int,
    vae_decode_mode: str,
    pbar,
) -> torch.Tensor:
    """Flash: one shared latent per image (no DiT tiles), neighborhood attention inside the DiT."""
    tile_size = int(dit.baked_latent_size) * 8
    if pbar is None:
        pbar = comfy.utils.ProgressBar(images.shape[0] * 3)
    latents = _encode_flash_latents(vae, images, upscale_factor, tile_size, overlap, pbar)
    corrected = _run_dit_stage_batch(
        model_patcher, dit, [[lat] for lat in latents], timestep, tile_batch_size, pbar
    )
    del latents
    results = _decode_flash_images(
        vae, images, [group[0] for group in corrected], upscale_factor, vae_decode_mode, pbar
    )
    return torch.cat(results, dim=0)


def upscale_images(
    model_patcher,
    vae,
    images: torch.Tensor,
    upscale_factor: int = 4,
    creativity: int = 4,
    overlap: float = 0.25,
    tile_batch_size: int = 1,
    one_step_t_override: float | str = "auto",
    vae_decode_mode: str = "fast_pixel_blend",
    pbar=None,
) -> torch.Tensor:
    """Upscale a batch of ComfyUI IMAGE tensors ``[B, H, W, 3]`` using a batch-wide 3-stage pipeline.

    ``pbar`` lets a caller that reports its own progress replace the per-tile progress bar.
    """
    vae_decode_mode = _VAE_DECODE_MODE_ALIASES.get(vae_decode_mode, vae_decode_mode)
    if vae_decode_mode not in VAE_DECODE_MODES:
        raise ValueError(
            f"Unsupported vae_decode_mode {vae_decode_mode!r}; expected one of {VAE_DECODE_MODES}"
        )

    if upscale_factor not in UPSCALE_FACTORS:
        raise ValueError(f"upscale_factor must be one of {UPSCALE_FACTORS}, got {upscale_factor!r}")
    dit = _validate_model_and_vae(model_patcher, vae)
    timestep = resolve_timestep(
        upscale_factor=upscale_factor,
        creativity=creativity,
        one_step_t_override=one_step_t_override,
        baked_timesteps=dit.baked_timesteps,
    )
    if getattr(dit, "flash_layout", None) is not None:
        return _upscale_images_flash(
            model_patcher, dit, vae, images, upscale_factor, timestep, overlap, tile_batch_size, vae_decode_mode, pbar
        )

    lat_tile = int(dit.baked_latent_size)
    tile_size = lat_tile * 8
    lq_tile = tile_size // upscale_factor
    latent_align = max(1, 8 // upscale_factor) if vae_decode_mode == "fast_latent_blend" else 1
    raw_stride = max(1, int(lq_tile * (1.0 - overlap)))
    stride = max(latent_align, (raw_stride // latent_align) * latent_align)

    plans: list[dict] = []
    total_tiles = 0
    for idx in range(images.shape[0]):
        nchw = images[idx : idx + 1, ..., :3].permute(0, 3, 1, 2).contiguous().float().cpu()
        padded, orig_h, orig_w = pad_to_min_tile(nchw, lq_tile, align=latent_align)
        tops = tile_positions(padded.shape[-2], lq_tile, stride)
        lefts = tile_positions(padded.shape[-1], lq_tile, stride)
        cells = [(row, col) for row in range(len(tops)) for col in range(len(lefts))]
        total_tiles += len(cells)
        plans.append(
            {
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
        )

    if pbar is None:
        pbar = comfy.utils.ProgressBar(total_tiles * 3)

    # Stage 1: Encode every tile across the batch once while VAE is resident.
    all_lq_latents = _encode_batch_tiles(vae, plans, tile_size, pbar)
    # Release padded CPU inputs before Stage 2 to keep host RAM lean on large batches.
    for plan in plans:
        plan.pop("padded_nchw", None)

    # Stage 2: Load DiT once and run all tiles across the batch back-to-back.
    all_corrected = _run_dit_stage_batch(
        model_patcher, dit, all_lq_latents, timestep, tile_batch_size, pbar
    )
    del all_lq_latents

    # Stage 3: Decode all images with a single resident non-mutating VAE pass.
    results = _decode_batch_tiles(
        vae, dit, plans, all_corrected, upscale_factor, tile_size, vae_decode_mode, pbar
    )
    return torch.cat(results, dim=0)
