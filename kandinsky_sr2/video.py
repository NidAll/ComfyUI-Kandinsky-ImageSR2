"""Video upscaling: the model runs on keyframes and its detail follows the motion to the frames between.

The detail a keyframe gains (upscaled minus bicubic) is warped along optical flow onto the bicubic upscale of
each frame between two keyframes, blended from both sides. A keyframe distance is halved until the motion can
be followed, so a scene cut, an occlusion or fast action gets more keyframes instead of smeared detail.
Frames are made one at a time: only two upscaled keyframes are held, whatever the clip length.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import logging
import os
from types import SimpleNamespace
from typing import NamedTuple

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import Input, InputImpl, Types

from .tiling import _cuda_ctx, _flash_reference, upscale_images

# Mean RGB difference at which a motion match is trusted by 1/e.
MATCH_SIGMA = 0.04
# Change of flow per pixel at which it is trusted by 1/e.
STRETCH_SIGMA = 0.3
# Share of a frame that may match neither keyframe before the keyframes move closer together.
MAX_UNMATCHED = 0.03
# Window (output pixels) and ceiling for restoring texture lost by averaging two keyframes.
DETAIL_RADIUS = 4
MAX_DETAIL_GAIN = 1.5


def _box(x: torch.Tensor, radius: int) -> torch.Tensor:
    return F.avg_pool2d(x, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False)


def _resize_flow(flow: torch.Tensor, height: int, width: int) -> torch.Tensor:
    scale = flow.new_tensor([width / flow.shape[-1], height / flow.shape[-2]]).view(1, 2, 1, 1)
    return F.interpolate(flow, size=(height, width), mode="bilinear", align_corners=False) * scale


def _warp(image: torch.Tensor, flow: torch.Tensor, mode: str = "bilinear") -> torch.Tensor:
    """Sample ``image`` at each pixel's position plus ``flow`` (pixels, xy)."""
    height, width = image.shape[-2:]
    x = torch.arange(width, device=flow.device, dtype=flow.dtype)
    y = torch.arange(height, device=flow.device, dtype=flow.dtype)[:, None]
    grid = torch.stack(((2 * (x + flow[:, 0]) + 1) / width - 1, (2 * (y + flow[:, 1]) + 1) / height - 1), dim=-1)
    return F.grid_sample(image, grid, mode=mode, padding_mode="border", align_corners=False)


def _gradients(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return (
        (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) / 2,
        (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) / 2,
    )


def _pyramid(frame: torch.Tensor) -> list[torch.Tensor]:
    levels = [frame]
    while min(levels[-1].shape[-2:]) >= 48:
        levels.append(F.avg_pool2d(levels[-1], 2))
    return levels


def estimate_flow(target: torch.Tensor, source: torch.Tensor, init: torch.Tensor | None = None) -> torch.Tensor:
    """Pyramidal Lucas-Kanade flow ``[1, 2, H, W]`` with ``source(p + flow) = target(p)``, warm-started by ``init``."""
    targets, sources = _pyramid(target), _pyramid(source)
    height, width = targets[-1].shape[-2:]
    flow = target.new_zeros((1, 2, height, width)) if init is None else _resize_flow(init, height, width)
    for tgt, src in zip(reversed(targets), reversed(sources)):
        flow = _resize_flow(flow, *tgt.shape[-2:])
        gx, gy = _gradients(tgt)
        xx, xy, yy = _box(torch.stack([(a * b).sum(1) for a, b in ((gx, gx), (gx, gy), (gy, gy))], dim=1), 3).unbind(1)
        xx, yy = xx + 1e-4, yy + 1e-4
        det = xx * yy - xy * xy
        for _ in range(4):
            error = _warp(src, flow) - tgt
            ex, ey = _box(torch.stack([(g * error).sum(1) for g in (gx, gy)], dim=1), 3).unbind(1)
            step = torch.stack((yy * ex - xy * ey, xx * ey - xy * ex), dim=1) / det[:, None]
            flow = _box(flow - step.clamp_(-2.0, 2.0), 2)
    return flow


class _Match(NamedTuple):
    """Motion from a frame to a keyframe; the maps are ``[1, 1, H, W]`` in 0..1."""

    flow: torch.Tensor
    same_color: torch.Tensor  # decides whether the keyframes are close enough
    trust: torch.Tensor  # decides how much detail each pixel takes


def _match(target: torch.Tensor, source: torch.Tensor, init: torch.Tensor | None) -> _Match:
    flow = estimate_flow(target, source, init)
    error = _box((_warp(source, flow) - target).abs().mean(dim=1, keepdim=True), 3)
    # Flow that stretches or swirls is a wrong match even where the colors happen to agree.
    stretch = _box(sum(g.square().sum(dim=1, keepdim=True) for g in _gradients(flow)).sqrt(), 1)
    same_color = torch.exp(-((error / MATCH_SIGMA) ** 2))
    return _Match(flow, same_color, same_color * torch.exp(-((stretch / STRETCH_SIGMA) ** 2)))


def _carry_detail(
    base: torch.Tensor,
    details: tuple[torch.Tensor, torch.Tensor],
    matches: tuple[_Match, _Match],
    position: float,
) -> torch.Tensor:
    """Add both keyframes' detail to a bicubic frame at ``position`` (0 = previous keyframe, 1 = next)."""
    size = base.shape[-2:]
    total = torch.zeros_like(base)
    weights = torch.full_like(base[:, :1], 1e-6)
    trusted = torch.zeros_like(weights)
    energy = torch.zeros_like(weights)
    for detail, match, share in zip(details, matches, (1.0 - position, position)):
        trust = F.interpolate(match.trust, size=size, mode="bilinear", align_corners=False)
        moved = _warp(detail, _resize_flow(match.flow, *size), mode="bicubic")
        total += moved * (trust * share)
        energy += moved.square().mean(dim=1, keepdim=True) * (trust * share)
        weights += trust * share
        trusted = torch.maximum(trusted, trust)
    total /= weights
    # Averaging two keyframes cancels texture they disagree on; restore its local strength so that
    # sharpness does not pulse between keyframes.
    blended = _box(total.square().mean(dim=1, keepdim=True), DETAIL_RADIUS)
    gain = (_box(energy / weights, DETAIL_RADIUS) / blended.clamp_min(1e-8)).sqrt_().clamp_(1.0, MAX_DETAIL_GAIN)
    # Full detail wherever a keyframe matches; it fades out only where neither does.
    return (base + total * gain * (2.0 * trusted).clamp_(max=1.0)).clamp_(0.0, 1.0)


def upscale_frames(
    upscale: Callable[[torch.Tensor], torch.Tensor],
    frames: torch.Tensor,
    upscale_factor: int,
    keyframe_interval: int,
    device: torch.device,
) -> Iterator[tuple[torch.Tensor, bool]]:
    """Yield ``(frame [H, W, 3] on device, is_keyframe)`` for each frame of an IMAGE batch, in order.

    ``upscale`` runs the model on one ``[1, H, W, 3]`` frame.
    """

    def load(index: int) -> torch.Tensor:
        return frames[index : index + 1, ..., :3].to(device=device, dtype=torch.float32).movedim(-1, 1)

    def keyframe(index: int) -> tuple[torch.Tensor, torch.Tensor]:
        result = upscale(frames[index : index + 1, ..., :3])
        # Room for both keyframes' detail and the warps, next to a model that may fill the card.
        comfy.model_management.free_memory(result.numel() * 4 * 8, device)
        result = result.to(device=device).movedim(-1, 1)
        return result, result - _flash_reference(load(index), upscale_factor)

    last = frames.shape[0] - 1
    left, (image, left_detail) = 0, keyframe(0)
    yield image[0].movedim(0, -1), True
    while left < last:
        source = load(left)
        ahead: dict[int, _Match] = {}
        span = min(keyframe_interval, last - left)
        while True:
            right = left + span
            for index in range(left + 1 + len(ahead), right):
                ahead[index] = _match(load(index), source, ahead[index - 1].flow if ahead else None)
            behind: dict[int, _Match] = {}
            unmatched = 0.0
            for index in range(right - 1, left, -1):
                behind[index] = _match(load(index), load(right), behind[index + 1].flow if behind else None)
                missed = torch.maximum(ahead[index].same_color, behind[index].same_color) < 0.5
                unmatched = max(unmatched, float(missed.float().mean()))
                if unmatched > MAX_UNMATCHED:
                    break
            if unmatched <= MAX_UNMATCHED:
                break
            span //= 2
        image, right_detail = keyframe(right)
        for index in range(left + 1, right):
            comfy.model_management.throw_exception_if_processing_interrupted()
            base = _flash_reference(load(index), upscale_factor)
            matches = (ahead[index], behind[index])
            between = _carry_detail(base, (left_detail, right_detail), matches, (index - left) / span)
            yield between[0].movedim(0, -1), False
        yield image[0].movedim(0, -1), True
        left, left_detail = right, right_detail


class _FrameStream:
    """Stands in for an IMAGE batch so ComfyUI's video encoder pulls each frame as it is made."""

    def __init__(self, shape: tuple[int, int, int, int], frames: Iterator[torch.Tensor]):
        self.shape = shape
        self._frames = frames

    def __iter__(self) -> Iterator[torch.Tensor]:
        return self._frames


def upscale_video(
    model_patcher,
    vae,
    video: Input.Video,
    upscale_factor: int = 2,
    creativity: int = 4,
    keyframe_interval: int = 8,
    overlap: float = 0.25,
    tile_batch_size: int = 1,
) -> Input.Video:
    """Upscale a VIDEO into a temporary file, keeping its audio, frame rate, bit depth and color space."""
    components = video.get_components()
    images = components.images
    count, height, width = images.shape[:3]
    # Video encoders need even sides; only x1 can produce an odd one.
    height, width = height * upscale_factor // 2 * 2, width * upscale_factor // 2 * 2
    device = model_patcher.load_device
    progress = comfy.utils.ProgressBar(count)
    keyframes = 0

    def upscale(frame: torch.Tensor) -> torch.Tensor:
        return upscale_images(
            model_patcher,
            vae,
            frame,
            upscale_factor=upscale_factor,
            creativity=creativity,
            overlap=overlap,
            tile_batch_size=tile_batch_size,
            vae_decode_mode="fast_latent_blend",
            pbar=SimpleNamespace(update=lambda _: None),
        )

    def stream() -> Iterator[torch.Tensor]:
        nonlocal keyframes
        for frame, is_keyframe in upscale_frames(upscale, images, upscale_factor, keyframe_interval, device):
            keyframes += is_keyframe
            yield frame[:height, :width]
            progress.update(1)

    color_space = video.get_color_space()
    folder, name, counter, _, _ = folder_paths.get_save_image_path(
        "kandinsky_sr2_video", folder_paths.get_temp_directory()
    )
    path = os.path.join(folder, f"{name}_{counter:05}_.mp4")
    upscaled = InputImpl.VideoFromComponents(
        Types.VideoComponents(
            images=_FrameStream((count, height, width, 3), stream()),
            audio=components.audio,
            frame_rate=components.frame_rate,
        ),
        bit_depth=video.get_bit_depth(),
        color_space="sRGB" if color_space == "auto" else color_space,
        chroma_subsampling=video.get_chroma_subsampling(),
    )
    try:
        with _cuda_ctx(device):
            upscaled.save_to(path, crf=14)
    except BaseException:
        if os.path.exists(path):
            os.remove(path)
        raise
    logging.info("KandinskyImageSR2: the model ran on %d of %d frames", keyframes, count)
    return InputImpl.VideoFromFile(path)
