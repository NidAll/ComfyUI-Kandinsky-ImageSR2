# Native Kandinsky ImageSR 2.0 for ComfyUI

Native ComfyUI custom nodes for [Kandinsky Lab's Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) — a prompt-free, deterministic 1-step generative image super-resolution transformer supporting `2x` and `4x` upscaling with calibrated `creativity` (`0..8`).

This pack requires zero ComfyUI core edits: it uses ComfyUI V3 `comfy_api.latest` nodes, `comfy.ops.mixed_precision_ops`, `CoreModelPatcher` with `fast_disk` dynamic VRAM offloading, `comfy.model_prefetch` async VBAR block lookahead, `comfy-kitchen` fused kernels (`adaln`, in-place `rms_rope_`, fused residual/activation `linear_input_act`), optional Triton fused residual/bias+AdaLN epilogues, and opaque `optimized_attention` dispatch (compatible with ComfyUI's stock **Model Attention Backend** node for INT8 Attention, SageAttention, FlashAttention-2, and PyTorch SDPA).

- **Transformer weights**: MIT License (Kandinsky Lab; see [licenses/MIT-kandinsky-image-sr.txt](licenses/MIT-kandinsky-image-sr.txt)).
- **Compatible VAE**: Standard 16-channel FLUX.1 VAE (`ae.safetensors`, Apache-2.0 by Black Forest Labs).
- **Package code**: GPL-3.0, with attributed MIT and Apache-2.0 notices listed in [NOTICE](NOTICE).

## Key Optimizations

1. **Precomputed FP32 modulation table folding (`2.36 GB → 58.8 MB`)**: All 50 `visual_modulation` FP32 matrices (one third of which are unused cross-attention parameters) only ever evaluate on the 19 fixed rows of `time_embed_table`. Folding them in FP32 ahead of time saves **2.31 GB** vs the official FP32 HF release (~1.13 GB vs a BF16 copy) and eliminates 51 FP32 GEMMs per tile. Unconverted single-file checkpoints are also auto-folded on load.
2. **Fused `to_qkv` (`2560 → 7680`)**: Cuts ConvRot-256 activation rotation and dynamic INT8 quantization from `3×` to `1×` per block (100 fewer kernel launches per tile) with per-row INT8 and grouped W4A8 scales. Unfused checkpoints (`to_query`/`to_key`/`to_value`) remain supported automatically (note: fusing QKV renames weight keys relative to unfused LoRAs).
3. **Kernel fusion & VBAR block prefetching**:
   - `ck.adaln(..., eps=1e-5)` and in-place `ck.rms_rope_` (with CPU-built RoPE frequencies matching Diffusers without 1-ULP CUDA `exp` drift).
   - `comfy.ops.linear_input_act` CUTLASS fused residual epilogues on quantized INT8/W4A8 weights (plus opt-in `fast_gelu_fusion` with `"gelu_tanh"`).
   - Optional Triton fused `bias+AdaLN` (quantized path) and `gated_residual+bias+AdaLN` (dense BF16 path) epilogues with automatic eager fallback, avoiding per-block FP32 intermediate materialization.
   - `comfy.model_prefetch` async VBAR lookahead across all 50 blocks + `out_layer` when partially offloaded, plus a measured `memory_required` override so non-FlashAttention setups do not over-reserve 3 GiB per tile.
   - `exact_mode` toggle on the loader disables DiT kernel fusions for A/B reference parity checks.
4. **Batch-wide 3-stage tiled runner & non-mutating FLUX.1 VAE acceleration**:
   - Encodes all tiles across the full image batch once while the FLUX.1 VAE is resident → loads the DiT once across all tiles in the batch (with automatic FP16 overflow retry) → decodes all images once via a shallow module view (`comfy_cast_weights=True`) that never modifies the shared VAE's parameter weights or dtype.
   - `vae_decode_mode` options:
     - `fast_pixel_blend` *(default)*: Per-tile pixel-space Hanning blend using a resident shallow-view `comfy-kitchen` `fused_norm` + `fp16_conv3d` decoder (with automatic BF16/FP32 retry if non-finite). Closest to upstream pixel-blend sharpness.
     - `fast_latent_blend`: Blends overlapping tiles in latent space before a VRAM-adaptive single-pass tiled decode; reduces redundant overlap decode area (~1.27× on low-VRAM 96-latent tiles, lower on larger GPUs) at the cost of slight pre-VAE smoothing.
     - `bf16_fused_pixel_blend`: Pixel-space Hanning blend using resident `fused_norm` in BF16 (no FP16 conv).
     - `exact_stock_pixel_blend`: Unfused stock resident decoder (`fused_norm=False`) for reference comparison.

## Checkpoint Variants

All three single-file `.safetensors` variants share the folded + fused-QKV native layout and drop straight into `ComfyUI/models/diffusion_models/`:

| File | Precision | Approx. Size | Notes |
| --- | --- | ---: | --- |
| `kandinsky-imagesr-2.0-int8-convrot.safetensors` | **INT8 ConvRot-256** (per-row + weight-MSE scales) | **~4.00 GB** | Recommended quality/speed balance; weight reconstruction gate `rel_l2 <= 0.02` |
| `kandinsky-imagesr-2.0-w4a8.safetensors` | **W4A8** (`asym_w4a8_int8`, G=16, ConvRot-256) | **~2.28 GB** | Low-VRAM option; fits resident on 4 GB GPUs with ~1.3–1.4 GB working headroom (weight gate `rel_l2 <= 0.12`) |
| `kandinsky-imagesr-2.0-bf16.safetensors` | **BF16** (folded + fused-QKV) | **~7.93 GB** | Full-precision reference for 12–24+ GB GPUs |

## Installation

Requires ComfyUI with V3 `comfy_api.latest` and (for quantized/fused CUDA fast paths) `comfy-kitchen >= 0.2.36`.

1. Clone or copy this repository into `ComfyUI/custom_nodes/ComfyUI-Kandinsky-ImageSR2`.
2. Place one of the `.safetensors` checkpoints above in `ComfyUI/models/diffusion_models/`.
3. Place the standard 16-channel FLUX.1 VAE (`ae.safetensors`) in `ComfyUI/models/vae/`.
4. Restart ComfyUI and import `workflows/upscale_4x.json` or `workflows/upscale_2x.json`.

This pack adds no runtime network downloads and requires no extra runtime packages beyond ComfyUI's own environment.

## Reproducing Conversion & Quantization (Kaggle 2× T4 or Local)

- **Kaggle 2× T4 notebook**: Open `notebooks/kaggle_quantize_and_upload.ipynb` on Kaggle with **GPU T4 ×2**, add your `HF_TOKEN` in Kaggle Secrets, set `HF_REPO_ID`, and click **Run All**. It downloads only the transformer shards, streams conversion without preloading all shards into RAM, quantizes with dedicated per-GPU worker queues, verifies reconstruction gates and protected tensors, and uploads all three checkpoints plus a Model Card to Hugging Face.
- **CLI**:
  ```sh
  PYTHONPATH=/path/to/comfyui-native-quantizer python scripts/quantize.py \
    /path/to/Kandinsky-ImageSR-2.0/transformer \
    --bf16-output kandinsky-imagesr-2.0-bf16.safetensors \
    --int8-output kandinsky-imagesr-2.0-int8-convrot.safetensors \
    --w4a8-output kandinsky-imagesr-2.0-w4a8.safetensors \
    --devices auto
  ```
  (Weight-MSE scale search for INT8 ConvRot is enabled by default; pass `--no-mse-scales` for faster absmax scaling.)

## Validation

Run the synthetic CPU/CUDA contract tests with your ComfyUI Python interpreter (core tests run with stock ComfyUI Python; optional Diffusers/quantizer parity tests run when `diffusers` and `comfyui-native-quantizer` are available):

```sh
python tests/test_contracts.py
python tests/test_contracts.py --cuda
python scripts/validate_tiny.py
```
