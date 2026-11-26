# Native Kandinsky ImageSR 2.0 for ComfyUI

Hyper-optimized native ComfyUI custom nodes for [Kandinsky Lab's Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) — a prompt-free, deterministic 1-step generative image super-resolution transformer supporting `2x` and `4x` upscaling with calibrated `creativity` (`0..8`).

This pack follows the zero-core-edit native architecture: it uses ComfyUI V3 `comfy_api.latest` nodes, `comfy.ops.mixed_precision_ops`, `CoreModelPatcher` with `fast_disk` dynamic VRAM offloading, `comfy-kitchen` fused kernels (`adaln`, in-place `rms_rope_`, fused residual/activation `linear_input_act`), and opaque `optimized_attention` dispatch (compatible with ComfyUI's stock **Model Attention Backend** node for INT8 Attention, SageAttention, FlashAttention-2, and PyTorch SDPA).

- **Transformer weights**: MIT License (Kandinsky Lab).
- **Compatible VAE**: Standard FLUX.1 `AutoencoderKL` (`ae.safetensors`, Apache-2.0 by Black Forest Labs).
- **Package code**: GPL-3.0, with attributed MIT and Apache-2.0 portions listed in [NOTICE](NOTICE).

## Key Optimizations

1. **Bit-exact 40× modulation table folding (`2.36 GB → 58.8 MB`, 0% math loss)**: All 50 `visual_modulation` FP32 matrices (1/3 of which are dead cross-attention parameters) evaluate only on the 19 fixed rows of `time_embed_table`. Pre-folding saves **2.31 GB** of disk and VRAM and eliminates 51 FP32 GEMMs per tile. Unconverted checkpoints are also auto-folded on load.
2. **Lossless fused `to_qkv` (`2560 → 7680`)**: Cuts ConvRot-256 activation rotation and dynamic INT8 quantization from `3×` to `1×` per block (100 fewer kernel launches per tile) with zero cross-row scale pollution thanks to per-row INT8 and grouped W4A8 scales. Unfused checkpoints (`to_query`/`to_key`/`to_value`) are also supported automatically.
3. **Full `comfy-kitchen` kernel fusion**:
   - `ck.adaln(..., eps=1e-5)` for all 101 AdaLN projections per tile.
   - In-place `ck.rms_rope_` for fused per-head QK-RMSNorm + interleaved 3D RoPE.
   - `comfy.ops.linear_input_act` fusing gated residual `addcmul` epilogues (plus optional `fast_gelu_fusion` using `"gelu_tanh"` to avoid the `[1, 4096, 10240]` FFN HBM round-trip).
4. **3-stage tiled runner + `comfy-kitchen` accelerated FLUX VAE decode**:
   - Encodes all tiles once with the 160 MB FLUX.1 VAE resident on GPU (exact BF16) → loads the DiT once to process all tiles back-to-back → frees DiT VRAM and decodes with `comfy-kitchen` fused `group_norm_silu_pad3d` + `strip_rows` + `fp16_conv3d` (avoiding ComfyUI's low-VRAM 3-pass `decode_tiled_` OOM fallback and keeping peak decode VRAM under ~900 MB).
   - `vae_decode_mode` offers three modes:
     - `fast_latent_blend` *(default)*: Blends overlapping tiles in latent space with boundary-aware Hanning windows and runs a single-pass non-OOM tiled decode (eliminating redundant overlap decodes, with automatic BF16 fallback if non-finite).
     - `fast_pixel_blend`: Exact upstream per-tile pixel-space Hanning blend using the resident `comfy-kitchen` `fp16_conv3d` decoder.
     - `exact_bf16_pixel_blend`: Exact upstream BF16 pixel-space Hanning blend using resident `fused_norm` BF16 decoding.

## Checkpoint Variants

All three single-file `.safetensors` variants share the folded + fused-QKV native layout and drop straight into `ComfyUI/models/diffusion_models/`:

| File | Precision | Approx. Size | Best For |
| --- | --- | ---: | --- |
| `kandinsky-imagesr-2.0-int8-convrot.safetensors` | **INT8 ConvRot-256** (per-row + MSE scales) | **~4.00 GB** | **Recommended default** — best quality/speed balance across Turing/Ampere/Ada/Hopper/Blackwell/ROCm |
| `kandinsky-imagesr-2.0-w4a8.safetensors` | **W4A8** (`asym_w4a8_int8`, G=16, ConvRot-256) | **~2.28 GB** | **4 GB VRAM GPUs** — fits 100% VRAM-resident with ~1.7 GB headroom |
| `kandinsky-imagesr-2.0-bf16.safetensors` | **BF16** (folded + fused-QKV lossless) | **~7.93 GB** | 12–24+ GB GPUs / lossless reference |

## Installation

Requires a ComfyUI installation with `comfy-kitchen >= 0.2.36`, native INT8 ConvRot / W4A8 ops, and ComfyUI V3 `comfy_api.latest`.

1. Clone or copy this repository into `ComfyUI/custom_nodes/ComfyUI-Kandinsky-ImageSR2`.
2. Place one of the `.safetensors` checkpoints above in `ComfyUI/models/diffusion_models/`.
3. Place the standard FLUX.1 VAE (`ae.safetensors` or `ae-bf16.safetensors`) in `ComfyUI/models/vae/`.
4. Restart ComfyUI and import `workflows/upscale_4x.json` or `workflows/upscale_2x.json`.

This pack adds no runtime network downloads and requires no extra runtime packages beyond ComfyUI's own PyTorch and `comfy-kitchen`.

## Reproducing Conversion & Quantization (Kaggle 2× T4 or Local)

- **Kaggle 2× T4 notebook**: Open `notebooks/kaggle_quantize_and_upload.ipynb` on Kaggle with **GPU T4 ×2**, add your `HF_TOKEN` in Kaggle Secrets, set `HF_REPO_ID`, and click **Run All**. It downloads only the transformer shards, quantizes in parallel across `cuda:0` + `cuda:1`, verifies all reconstruction gates and protected tensors, and uploads all three checkpoints plus a Model Card to Hugging Face.
- **CLI**:
  ```sh
  PYTHONPATH=/path/to/comfyui-native-quantizer python scripts/quantize.py \
    /path/to/Kandinsky-ImageSR-2.0/transformer \
    --bf16-output kandinsky-imagesr-2.0-bf16.safetensors \
    --int8-output kandinsky-imagesr-2.0-int8-convrot.safetensors \
    --w4a8-output kandinsky-imagesr-2.0-w4a8.safetensors \
    --mse-scales --devices auto
  ```

## Validation

Run the synthetic CPU/CUDA contract and parity tests with your ComfyUI Python interpreter (no model download required):

```sh
python tests/test_contracts.py
python scripts/validate_tiny.py
```
