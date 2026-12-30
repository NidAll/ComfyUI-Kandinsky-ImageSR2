# Kandinsky ImageSR 2.0 for ComfyUI

Native ComfyUI custom nodes for [Kandinsky Lab's Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0), a **1-step, prompt-free** generative image upscaler. It does **2×** and **4×** super-resolution, plus **1×** native-resolution enhancement (same size, sharper detail). It also upscales **videos**, running the model on keyframes only.

The pack runs both models in the family with the same nodes:

- **Kandinsky-ImageSR-2.0 (4B)**, the full model. It works on 1024 px tiles with full attention.
- **Kandinsky-ImageSR-2.0 Flash (2B)**, a pruned 47-block model. It upscales the whole image as one latent with 31×31 neighborhood attention, so there are no transformer tiles or seams to blend.

No prompts, no samplers, and no edits to ComfyUI core: load a model, load the standard FLUX.1 VAE (`ae.safetensors`), connect your image, and upscale.

---

## Quick Start

### 1. Install
Requires a recent ComfyUI installation with V3 nodes (`comfy_api.latest`) and `comfy-kitchen >= 0.2.36` for the quantized and fused CUDA fast paths. Triton (bundled with PyTorch on Linux) enables the fused kernels; without it the pack falls back to plain PyTorch. No extra Python packages or runtime downloads are needed.

```sh
cd ComfyUI/custom_nodes
git clone https://github.com/NidAll/ComfyUI-Kandinsky-ImageSR2.git
```

### 2. Download Models
Put the upscaler checkpoint in `ComfyUI/models/diffusion_models/` and the **FLUX.1 VAE (`ae.safetensors`)** in `ComfyUI/models/vae/`. Both models use the same VAE.
*(It must be the standard 16-channel FLUX.1 VAE. SDXL, SD3 and FLUX.2 VAEs are incompatible and are rejected with a clear error.)*

#### Full model (4B)

Download from [NidAll/Kandinsky-ImageSR-2.0-ComfyUI](https://huggingface.co/NidAll/Kandinsky-ImageSR-2.0-ComfyUI) and pick one variant:

| Checkpoint | Size | Recommended for |
| --- | ---: | --- |
| `kandinsky-imagesr-2.0-int8-convrot.safetensors` | **~4.00 GB** | **Recommended default**: near-lossless quality with fast INT8 execution (6–8+ GB GPUs, or 4 GB GPUs with offloading) |
| `kandinsky-imagesr-2.0-w4a8.safetensors` | **~2.28 GB** | **Low-VRAM GPUs (4 GB)**: fits fully in VRAM, so multi-tile upscales avoid PCIe offloading |
| `kandinsky-imagesr-2.0-bf16.safetensors` | **~7.95 GB** | **Full-precision reference** (12–24+ GB GPUs) |

*(Raw unconverted single-file checkpoints from either upstream release also load and are folded automatically. The current upstream file stores its modulation tables in BF16; the converted checkpoints above carry them in exact FP32.)*

#### Flash model (2B)

Use Kandinsky Lab's own Flash files (MIT). They load as they are, with no conversion:

| Checkpoint | Size | Status |
| --- | ---: | --- |
| [`Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot) | **~2.08 GB** | **Recommended**: tested on real weights |
| [`transformer/diffusion_pytorch_model.safetensors`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash/tree/main/transformer) from the BF16 Diffusers repo | **~4.07 GB** | Supported: same tensor names as the INT8 file; the layout is read from tensor shapes. Rename it (for example `Kandinsky-ImageSR-2.0-Flash-bf16.safetensors`) so you can tell it apart in the loader |
| [`Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot.safetensors`](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot) | **~1.20 GB** | Not tested yet |

Don't mix Flash and 4B weights in one file.

#### Which model?

| | Full (4B) | Flash (2B) |
| --- | --- | --- |
| Transformer | 50 blocks of equal width | 47 pruned blocks with per-block widths, plus a bridge layer before block 35 |
| Attention | full attention inside each 1024 px tile | 31×31 neighborhood around each token |
| How the image is processed | overlapping 1024 px tiles, blended back together | the whole image as one latent |
| Color | as the model outputs it | low frequencies matched to a bicubic upscale of the input (wavelet filter), as upstream does |
| **Masked Dual** node | supported | not supported (clear error): it mixes creativity per tile |

Upstream reports Flash at about 1.3× the speed of its accelerated 4B pipeline with the same VAE (H100, 4096² output). Results depend on image size and GPU.

#### Flash notes

- All the speed paths below stay on: INT8 kernels, fused AdaLN, RMS-RoPE and residual epilogues, VBAR prefetch and the accelerated VAE.
- `overlap` sets the VAE encode tile overlap; the transformer has no tiles. `tile_batch_size` batches whole images of one IMAGE batch.
- Small images are padded to at least 496 px, so Flash always sees the full neighborhood.
- On CUDA, neighborhood attention runs in a fused Triton kernel that never builds key regions or masks. It skips the global attention backend flags (such as `--use-ck-attention`). Pick a backend with **Model Attention Backend** and Flash uses that backend instead, through the masked path. The masked path also runs in `exact_mode`, on CPU, and when Triton is missing.
- The residual stream stays in BF16/FP16 like the 4B path. Upstream Flash keeps it in FP32. On a real image at 4× this moved the corrected latent by 0.5% relative L2, the same order as the noise between BF16 kernel paths.

> **1× mode needs the 26-timestep checkpoints** (upstream x1 release, Nov 2026). Flash ships with all 26. 4B checkpoints downloaded before that release bake only 19 timesteps: they still run 2×/4× unchanged and 1× at creativity `5–8`, and report a clear error for 1× creativity `0–4`. Re-download your variant to get the full 1× range.

### 3. Run a Workflow
Restart ComfyUI and drag in a ready-made workflow. They work with either model: pick a 4B or Flash file in the loader.
- `workflows/upscale_4x.json`
- `workflows/upscale_2x.json`
- `workflows/upscale_1x.json` (native-resolution enhancement)
- `workflows/upscale_video_2x.json` (video, set up for Flash)

Basic graph:

```text
Kandinsky ImageSR 2.0 Model ──(MODEL)──▶ Kandinsky ImageSR 2.0 Upscale ──▶ SaveImage
VAELoader (ae.safetensors)  ──(VAE)────▶         ▲
LoadImage                   ──(IMAGE)──┘
```

> **Tip:** You can optionally place ComfyUI's built-in **Model Attention Backend** node between the loader and the upscale node to pick SageAttention, INT8 Attention, FlashAttention, or SDPA. Do **not** wire this `MODEL` into `KSampler` — Kandinsky-ImageSR-2.0 is a dedicated 1-step upscaler.

---

## How to Use the Nodes & Settings

### Node 1: `Kandinsky ImageSR 2.0 Model` *(category: `loaders`)*

Loads the upscaler checkpoint into ComfyUI's native memory manager.

| Setting | Default | What it does & when to change it |
| --- | --- | --- |
| **`model_name`** | — | Pick your Kandinsky-ImageSR-2.0 or Flash `.safetensors` file from `models/diffusion_models/`. The loader detects which model it is. |
| **`compute_dtype`** | `auto` | Inference precision. **`auto`** picks `bfloat16` on newer GPUs (Ampere+) and `float16` on older cards (Turing) with automatic overflow protection. Leave on `auto` unless troubleshooting. |
| **`fast_gelu_fusion`** | `false` | Fuses an approximate GELU activation directly into quantized INT8/W4A8 layers. Turning this **`true`** gives a small (~2–3%) speedup and slightly lower peak VRAM on INT8/W4A8 with virtually no visible change. Has no effect on BF16 checkpoints. |
| **`exact_mode`** | `false` | Turns off fused kernels so the model runs in plain PyTorch math. Leave **`false`** for normal use; turn **`true`** only if you want to compare against an unfused reference. |

---

### Node 2: `Kandinsky ImageSR 2.0 Upscale` *(category: `image/upscaling`)*

Encodes the input image, runs the 1-step upscaler across tiles (or over the whole image with Flash), and decodes the high-resolution result.

| Setting | Default | What it does & when to change it |
| --- | --- | --- |
| **`upscale_factor`** | `4` | Choose **`4`** (4× upscale), **`2`** (2× upscale), or **`1`** (native-resolution enhancement: same size, sharper detail). All are built into the same model. |
| **`creativity`** | `4` | Controls how strongly the model invents fine detail (`0` to `8`).<br>• **`0–3`**: Stays very faithful to the original — best for **faces, text, and logos**.<br>• **`4`**: Upstream's recommended balance (flow timestep `0.244` at 4×, `0.15` at 2×, `0.05` at 1×).<br>• **`5–8`**: Adds richer micro-texture (skin, hair, fabric, foliage) with a higher chance of slightly altering tiny details. |
| **`overlap`** | `0.25` | How much adjacent tiles overlap for smooth blending (`0.0` to `0.75`). Keep at **`0.25`** to avoid tile seams. Lowering to `0.10–0.15` is faster with fewer tiles; `0.0` disables overlap cleanly without black seams (useful for quick drafts). With Flash it only sets the VAE encode tile overlap. |
| **`tile_batch_size`** | `1` | How many 1024×1024 tiles run in parallel through the upscaler. Keep at **`1`** on 4–8 GB GPUs; increase to **`2–4`** on 16–24+ GB GPUs for faster multi-tile upscales. With Flash it batches whole images instead. |
| **`one_step_t_override`** | `auto` | Lets you pick one of the model's 26 exact internal flow timesteps manually (`0.005–0.118` suit 1×, `0.07–0.30` 2×, `0.17–0.38` 4×). Leave on **`auto`** to let `creativity` + `upscale_factor` choose it for you. |
| **`vae_decode_mode`** | `fast_pixel_blend` | Controls how tiles are decoded back into pixels:<br>• **`fast_pixel_blend`** *(default)*: Fast GPU decode with pixel-space tile blending — sharpest and closest to upstream quality.<br>• **`fast_latent_blend`**: Blends tiles before decoding; noticeably faster and lower VRAM on large multi-tile (2K/4K) images, with slightly softer overlap zones.<br>• **`bf16_fused_pixel_blend`**: Same as `fast_pixel_blend`, using BF16 instead of FP16 convolutions.<br>• **`exact_stock_pixel_blend`**: Unfused stock VAE decoding for reference comparisons. |

---

### Node 3: `Kandinsky ImageSR 2.0 Upscale (Masked Dual)` *(category: `image/upscaling`)*

4B only (Flash raises a clear error). Applies two different creativity levels in a **single VAE encode** and a single partitioned DiT pass: `creativity_protect` (lower, more faithful) inside an optional `protect_mask` (e.g. faces, text, logos) and `creativity_base` (higher detail) everywhere else.

- **Tile partitioning:** Tiles that never touch `protect_mask` run only the base DiT pass; fully protected tiles run only the protect DiT pass; only boundary tiles run both and blend smoothly in pixel space using replicate-padded Gaussian feathering.
- **Zero-mask / equal-creativity fast path:** When `protect_mask` is omitted/empty or `creativity_base == creativity_protect` (with matching overrides), the node delegates directly to standard single-pass `upscale_images`.
- **Outputs:** `(IMAGE, stats)` where `stats` is a JSON string reporting `factor`, resolved timesteps (`t_base`, `t_protect`), and tile counts (`base_tiles`, `protect_tiles`, `mixed_tiles`, `total_tiles`).

| Setting | Default | What it does |
| --- | --- | --- |
| **`upscale_factor`** | `4` | Integer factor `1`, `2` or `4` (other values are rejected), wireable directly from dynamic factor-resolver nodes. |
| **`creativity_base`** | `6` | Creativity (`0–8`) applied outside `protect_mask`. |
| **`creativity_protect`** | `2` | Creativity (`0–8`) applied inside `protect_mask`. |
| **`feather_px`** | `24` | Replicate-padded Gaussian feather radius (in output pixels) along the `protect_mask` transition. |
| **`protect_mask`** *(optional)* | — | ComfyUI `MASK` (`1.0` = protected region, `0.0` = base region); automatically resized to output dimensions. |

---

### Node 4: `Kandinsky ImageSR 2.0 Video Upscale` *(category: `video`)*

Takes a `VIDEO` (from **Load Video** or **Create Video**) and returns an upscaled `VIDEO` with the same audio, frame rate and length. Connect it to **Save Video**; on `auto`, Save Video copies the result without encoding it again.

The model runs on keyframes. For each frame between two of them, the node upscales the frame with a bicubic filter and adds the detail of both keyframes, moved along with the motion. This is much faster than running the model on every frame, and it flickers less, because the model invents slightly different detail each time it runs.

| Setting | Default | What it does & when to change it |
| --- | --- | --- |
| **`upscale_factor`** | `2` | **`2`**, **`4`** or **`1`**. `4` makes four times as many pixels as `2` and takes about five times as long. |
| **`creativity`** | `4` | Same as in the image node. |
| **`keyframe_interval`** | `8` | Most frames between two runs of the model. The node adds keyframes by itself where the picture changes too much to follow (fast motion, flashes, fades). Lower it to `4` if moving detail looks soft; `1` runs the model on every frame. |
| **`overlap`**, **`tile_batch_size`** | `0.25`, `1` | Advanced; same as in the image node. |

- **Fastest setup:** Flash with the `taef1` VAE (**Load VAE** lists it when its files are in `models/vae_approx/`). Flat areas come out slightly rougher than with `ae.safetensors`.
- **Memory:** output frames go straight to a temporary file, so 4× needs no extra RAM. The input clip is held in RAM uncompressed, as ComfyUI does for any video: about 12 bytes per pixel per frame. Split very long clips.

---

## What Makes This Pack Fast (Plain-English Summary)

- **Removed 2.31 GB of redundant weights without losing accuracy:** In the original release, a large set of modulation layers only ever runs on 26 fixed timestep values (and a third of those weights are unused). Precomputing that small FP32 lookup table shrinks this part from **2.36 GB down to ~80 MB** and removes 51 matrix multiplies per tile. (Upstream now ships a similar table, but in BF16; ours keeps FP32.)
- **Combined Q/K/V projections:** Merging three separate attention projections into one cuts per-block quantized activation work by 3× (100 fewer GPU kernel launches per tile).
- **Fused GPU operations:** Uses `comfy-kitchen` kernels and lightweight Triton kernels (with automatic PyTorch fallback) to merge normalization, positional embeddings, bias adds, and residual updates into fewer memory passes.
- **Smart 3-stage tiling & memory streaming:** Instead of swapping the VAE and upscaler in and out of VRAM on every tile or image, the node encodes all tiles across the whole batch once, runs the upscaler once (prefetching upcoming blocks in the background when VRAM is tight), and decodes once.
- **Neighborhood attention without gathers (Flash):** A fused Triton kernel computes each token's 31×31 window inside the kernel, so it never copies key regions or builds masks.
- **Fast, safe VAE encoding and decoding:** Keeps the 160 MB FLUX.1 VAE resident on GPU so ComfyUI doesn't fall back to slow multi-pass tiled decoding. Weights are cast per call, so your shared VAE stays untouched for later nodes. The encoder uses fused normalization plus FP16 convolutions and attention where the GPU supports them, and retries in BF16 or FP32 if a value overflows. Decode tiles are shaped so that as little of the image as possible is decoded twice.

---

## Reproducing the Quantized Checkpoints (Optional)

This covers the 4B model; Flash uses Kandinsky Lab's files as they are. You can rebuild all three checkpoints (`BF16`, `INT8 ConvRot`, `W4A8`) from the official Hugging Face release. The current release ships its block modulation as a BF16 table, so the converter also reads the first release's FP32 `visual_modulation` weights (`--modulation-source`) and rebuilds exact FP32 tables for all 26 timesteps. It checks that both releases share identical `time_embed_table` rows and that the rebuild matches the upstream BF16 table to rounding error.

- **Kaggle (2× T4 GPUs):** Upload `notebooks/kaggle_quantize_and_upload.ipynb` to Kaggle with **GPU T4 ×2**, add your `HF_TOKEN` secret, set `HF_REPO_ID` in Cell 1, and click **Run All**. It downloads the current release, range-reads only the ~2.4 GB of FP32 modulation weights from the first release, balances work across both GPUs, checks reconstruction gates, and uploads the checkpoints + model card to Hugging Face.
- **Local CLI:**
  ```sh
  PYTHONPATH=/path/to/comfyui-native-quantizer python scripts/quantize.py \
    /path/to/Kandinsky-ImageSR-2.0/transformer \
    --modulation-source /path/to/first-release/transformer \
    --bf16-output kandinsky-imagesr-2.0-bf16.safetensors \
    --int8-output kandinsky-imagesr-2.0-int8-convrot.safetensors \
    --w4a8-output kandinsky-imagesr-2.0-w4a8.safetensors \
    --devices auto
  ```
  *(INT8 weight-MSE scale refinement is enabled by default; pass `--no-mse-scales` for faster absmax scaling.)*

---

## Testing & Licenses

Run the synthetic tests with your ComfyUI Python interpreter (no model weights required):

```sh
python tests/test_contracts.py
python tests/test_contracts.py --cuda
python tests/test_masked_dual.py
python tests/test_masked_dual.py --cuda
python tests/test_video.py
python tests/test_video.py --cuda
```

- **Package code:** GPL-3.0 ([LICENSE](LICENSE)), with third-party attributions in [NOTICE](NOTICE).
- **Kandinsky-ImageSR-2.0 and Flash models & architecture:** MIT License by Kandinsky Lab ([licenses/MIT-kandinsky-image-sr.txt](licenses/MIT-kandinsky-image-sr.txt)).
- **FLUX.1 VAE (`ae.safetensors`):** Apache-2.0 by Black Forest Labs ([licenses/Apache-2.0.txt](licenses/Apache-2.0.txt)).
