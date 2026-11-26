"""ComfyUI V3 nodes for Kandinsky-ImageSR-2.0."""

from __future__ import annotations

import torch
import folder_paths
from comfy_api.latest import io

from .integration import load_model
from .tiling import VAE_DECODE_MODES, upscale_images

_COMPUTE_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


class KandinskyImageSR2Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSR2Loader",
            display_name="Kandinsky ImageSR 2.0 Model",
            category="loaders",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    options=folder_paths.get_filename_list("diffusion_models"),
                ),
                io.Combo.Input(
                    "compute_dtype",
                    options=["bfloat16", "float16"],
                    default="bfloat16",
                ),
                io.Boolean.Input(
                    "fast_gelu_fusion",
                    default=False,
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model_name: str, compute_dtype: str = "bfloat16", fast_gelu_fusion: bool = False):
        if compute_dtype not in _COMPUTE_DTYPES:
            raise ValueError(f"Unsupported compute_dtype: {compute_dtype!r}")
        model_path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        patcher = load_model(
            model_path,
            compute_dtype=_COMPUTE_DTYPES[compute_dtype],
            fast_gelu_fusion=fast_gelu_fusion,
        )
        return io.NodeOutput(patcher)


class KandinskyImageSR2Upscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSR2Upscale",
            display_name="Kandinsky ImageSR 2.0 Upscale",
            category="image/upscaling",
            inputs=[
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Image.Input("image"),
                io.Combo.Input("upscale_factor", options=["4", "2"], default="4"),
                io.Int.Input("creativity", default=4, min=0, max=8, step=1),
                io.Float.Input("overlap", default=0.25, min=0.0, max=0.75, step=0.05),
                io.Int.Input("tile_batch_size", default=1, min=1, max=8, step=1),
                io.Float.Input(
                    "one_step_t_override",
                    default=0.0,
                    min=0.0,
                    max=0.99,
                    step=0.0005,
                ),
                io.Combo.Input(
                    "vae_decode_mode",
                    options=list(VAE_DECODE_MODES),
                    default="fast_latent_blend",
                ),
            ],
            outputs=[io.Image.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        vae,
        image: torch.Tensor,
        upscale_factor: str = "4",
        creativity: int = 4,
        overlap: float = 0.25,
        tile_batch_size: int = 1,
        one_step_t_override: float = 0.0,
        vae_decode_mode: str = "fast_latent_blend",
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
            one_step_t_override=float(one_step_t_override),
            vae_decode_mode=vae_decode_mode,
        )
        return io.NodeOutput(out)
