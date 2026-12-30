"""ComfyUI V3 nodes for Kandinsky-ImageSR-2.0."""

from __future__ import annotations

import torch
import folder_paths
from comfy_api.latest import io

from .integration import load_model
from .model import DEFAULT_BAKED_TIMESTEPS
from .tiling import VAE_DECODE_MODES, upscale_images
from .video import upscale_video

_COMPUTE_DTYPES: dict[str, torch.dtype | None] = {
    "auto": None,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

_TIMESTEP_OVERRIDE_OPTIONS: list[str] = ["auto"] + [f"{t:g}" for t in DEFAULT_BAKED_TIMESTEPS]


class KandinskyImageSR2Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSR2Loader",
            display_name="Kandinsky ImageSR 2.0 Model",
            category="loaders",
            description="Load a Kandinsky-ImageSR-2.0 single-file checkpoint: 4B (BF16, INT8 ConvRot, W4A8, or unconverted) or Flash 2B.",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list("diffusion_models"),
                    tooltip="Kandinsky-ImageSR-2.0 .safetensors checkpoint in models/diffusion_models/.",
                ),
                io.Combo.Input(
                    "compute_dtype",
                    options=["auto", "bfloat16", "float16"],
                    default="auto",
                    tooltip="Inference precision. 'auto' picks BF16 on Ampere+ and FP16 on Turing (with overflow guard).",
                ),
                io.Boolean.Input(
                    "fast_gelu_fusion",
                    default=False,
                    tooltip="Fuse tanh-approximate GELU into quantized FFN out_layer epilogues (slightly faster, minor numeric delta).",
                ),
                io.Boolean.Input(
                    "exact_mode",
                    default=False,
                    tooltip="Disable DiT kernel fusions (kitchen AdaLN/RMS-RoPE, Triton epilogues, fast GELU) for reference parity checks.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model_name: str,
        compute_dtype: str = "auto",
        fast_gelu_fusion: bool = False,
        exact_mode: bool = False,
    ):
        if compute_dtype not in _COMPUTE_DTYPES:
            raise ValueError(f"Unsupported compute_dtype: {compute_dtype!r}")
        model_path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        patcher = load_model(
            model_path,
            compute_dtype=_COMPUTE_DTYPES[compute_dtype],
            fast_gelu_fusion=fast_gelu_fusion,
            exact_mode=exact_mode,
        )
        return io.NodeOutput(patcher)


class KandinskyImageSR2Upscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSR2Upscale",
            display_name="Kandinsky ImageSR 2.0 Upscale",
            category="image/upscaling",
            description="Prompt-free 1-step generative super-resolution (4x/2x) or native-resolution enhancement (1x) using Kandinsky-ImageSR-2.0 and the FLUX.1 VAE.",
            inputs=[
                # Any-type ("*") inputs receive slot 0 when this node is bypassed, so IMAGE goes first.
                io.Image.Input(
                    "image",
                    tooltip="Input image or image batch to upscale.",
                ),
                io.Model.Input(
                    "model",
                    tooltip="MODEL from Kandinsky ImageSR 2.0 Model (optionally patched via Model Attention Backend).",
                ),
                io.Vae.Input(
                    "vae",
                    tooltip="Standard 16-channel FLUX.1 VAE (ae.safetensors).",
                ),
                io.Combo.Input(
                    "upscale_factor",
                    options=["4", "2", "1"],
                    default="4",
                    tooltip="Target spatial upscale factor: 4x, 2x, or 1 for native-resolution enhancement (same size, sharper detail).",
                ),
                io.Int.Input(
                    "creativity",
                    default=4,
                    min=0,
                    max=8,
                    step=1,
                    tooltip="Calibrated detail strength (0 = most faithful, 4 = default balance, 8 = strongest hallucinated detail).",
                ),
                io.Float.Input(
                    "overlap",
                    default=0.25,
                    min=0.0,
                    max=0.75,
                    step=0.05,
                    tooltip="Tile overlap fraction for boundary-aware Hanning blending (0.25 recommended; 0.0 disables overlap safely).",
                ),
                io.Int.Input(
                    "tile_batch_size",
                    default=1,
                    min=1,
                    max=8,
                    step=1,
                    tooltip="Number of 1024x1024 tiles processed in parallel by the DiT (use 1 on low-VRAM GPUs).",
                ),
                io.Combo.Input(
                    "one_step_t_override",
                    options=_TIMESTEP_OVERRIDE_OPTIONS,
                    default="auto",
                    tooltip="Override the baked 1-step flow timestep directly, or leave 'auto' to use creativity + upscale_factor.",
                ),
                io.Combo.Input(
                    "vae_decode_mode",
                    options=list(VAE_DECODE_MODES),
                    default="fast_pixel_blend",
                    tooltip="VAE decode strategy: fast_pixel_blend (recommended default), fast_latent_blend (fastest on multi-tile, slightly softer), bf16_fused_pixel_blend, or exact_stock_pixel_blend (unfused reference).",
                ),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        model,
        vae,
        upscale_factor: str = "4",
        creativity: int = 4,
        overlap: float = 0.25,
        tile_batch_size: int = 1,
        one_step_t_override: str | float = "auto",
        vae_decode_mode: str = "fast_pixel_blend",
    ):
        factor = int(upscale_factor)
        out = upscale_images(
            model_patcher=model,
            vae=vae,
            images=image,
            upscale_factor=factor,
            creativity=int(creativity),
            overlap=float(overlap),
            tile_batch_size=int(tile_batch_size),
            one_step_t_override=one_step_t_override,
            vae_decode_mode=vae_decode_mode,
        )
        return io.NodeOutput(out)


class KandinskyImageSR2VideoUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSR2VideoUpscale",
            display_name="Kandinsky ImageSR 2.0 Video Upscale",
            category="video",
            search_aliases=["video upscale", "video super resolution", "upscale video"],
            description="Fast video upscaling: the model runs on keyframes and its detail follows the motion to the frames between. Keeps audio and frame rate.",
            inputs=[
                # Any-type ("*") inputs receive slot 0 when this node is bypassed, so VIDEO goes first.
                io.Video.Input(
                    "video",
                    tooltip="Video to upscale, from Load Video or Create Video.",
                ),
                io.Model.Input(
                    "model",
                    tooltip="MODEL from Kandinsky ImageSR 2.0 Model. Flash is the fastest.",
                ),
                io.Vae.Input(
                    "vae",
                    tooltip="Standard 16-channel FLUX.1 VAE (ae.safetensors), or taef1 for more speed and slightly rougher flat areas.",
                ),
                io.Combo.Input(
                    "upscale_factor",
                    options=["4", "2", "1"],
                    default="2",
                    tooltip="Target spatial upscale factor. 4x makes four times as many pixels as 2x and takes about five times as long.",
                ),
                io.Int.Input(
                    "creativity",
                    default=4,
                    min=0,
                    max=8,
                    step=1,
                    tooltip="Calibrated detail strength (0 = most faithful, 4 = default balance, 8 = strongest hallucinated detail).",
                ),
                io.Int.Input(
                    "keyframe_interval",
                    default=8,
                    min=1,
                    max=32,
                    step=1,
                    tooltip="Most frames between two runs of the model. Higher is faster. Fast motion and cuts get more keyframes automatically. 1 runs the model on every frame.",
                ),
                io.Float.Input(
                    "overlap",
                    default=0.25,
                    min=0.0,
                    max=0.75,
                    step=0.05,
                    advanced=True,
                    tooltip="Tile overlap fraction, as in the image node.",
                ),
                io.Int.Input(
                    "tile_batch_size",
                    default=1,
                    min=1,
                    max=8,
                    step=1,
                    advanced=True,
                    tooltip="1024x1024 tiles the 4B model processes in parallel. No effect with Flash.",
                ),
            ],
            outputs=[io.Video.Output()],
        )

    @classmethod
    def execute(
        cls,
        video,
        model,
        vae,
        upscale_factor: str = "2",
        creativity: int = 4,
        keyframe_interval: int = 8,
        overlap: float = 0.25,
        tile_batch_size: int = 1,
    ):
        return io.NodeOutput(
            upscale_video(
                model,
                vae,
                video,
                upscale_factor=int(upscale_factor),
                creativity=int(creativity),
                keyframe_interval=int(keyframe_interval),
                overlap=float(overlap),
                tile_batch_size=int(tile_batch_size),
            )
        )
