# Native Kandinsky ImageSR 2.0 owner

Keep runtime implementation, nodes, workflows, conversion scripts, notebooks and tests in this package. Do not edit ComfyUI core and do not monkey-patch `comfy.model_detection` or `comfy.supported_models`.

Use native ComfyUI V3 `comfy_api.latest` nodes, `comfy.ops.mixed_precision_ops`, `CoreModelPatcher` with `fast_disk`, `comfy.model_prefetch` async VBAR lookahead, `comfy.quant_ops.ck.adaln` (`eps=1e-5`), in-place `comfy.quant_ops.ck.rms_rope_`, `comfy.ops.linear_input_act` fused residual/activation epilogues, optional Triton fused bias/residual+AdaLN epilogues (with eager fallback), and opaque `ComfyAttention` / `AttentionTensorContainer` / `optimized_attention`. Keep the loader output type as `MODEL` (for stock **Model Attention Backend** compatibility) with explicit `KandinskyImageSR2Transformer` validation in `KandinskyImageSR2Upscale` and a clear error in `KandinskyImageSR2Model._apply_model`.

Preserve the upstream numerical and safety contracts:
- FLUX.1 VAE latents are scaled by `scaling_factor = 0.3611` ONLY — do NOT apply `shift_factor = 0.1159`. Validate that the connected VAE is a 16-channel 8x FLUX.1 `AutoencodingEngine` (no `bn`, no learned `post_quant_conv`).
- Never call `.to()` on the shared `vae.first_stage_model` parameters and never `copy.copy()` leaf VAE modules (cloning breaks `aimdo` VBAR `_pins` identity and overflows `HostBuffer`). Always use `_scoped_vae_flags` (`try/finally` setting `comfy_cast_weights=True` and `fused_norm` on the original modules), scoped `allow_fp16_accumulation`, and non-finite retry in BF16/FP32.
- Build 3D RoPE frequencies/trig on CPU before transferring to device so CUDA and CPU match Diffusers without 1-ULP `exp` drift. Keep `exact_mode` unfused and matching Diffusers QK-RMSNorm rounding.
- Treat non-overlapping tile edges as flat boundaries so `overlap=0.0` produces zero-seam outputs. Run Stages 1-3 across the whole image batch under `comfy.model_management.cuda_device_context`.
- Baked zero-text modulation tables (`modulation_table`, `xattn_bias_table`) stay in FP32; boundary projections (`visual_embeddings`, `out_layer`), QK norms, and biases remain at source precision.
- Flash (47 pruned blocks, `bridge` + FP32 `bridge_bias` before block 35, per-block heads/FF widths from tensor shapes checked against `flash_layout` metadata, upstream `qkv.*` renamed to `to_qkv.*`) runs one shared latent per image: bicubic → replicate-pad to ≥ 496 px and a 16 px multiple → blended VAE encode → 31×31 shifted-edge neighborhood attention dispatched through `optimized_attention` with an additive mask → VAE decode → crop → wavelet color fix against the bicubic reference. Masked Dual rejects Flash.
- Both folded+fused-QKV native checkpoints (`bf16`, `int8-convrot`, `w4a8`) and raw unconverted single-file checkpoints (auto-folded on load) must remain loadable, with fast safetensors header-first validation before full load.
- Keep `notebooks/kaggle_quantize_and_upload.ipynb` embedded `quantize.py` byte-identical to `scripts/quantize.py` and keep `licenses/MIT-kandinsky-image-sr.txt` shipped alongside `NOTICE`.
- Do not add persistent model-owned tensor caches, `torch.no_grad` / `torch.inference_mode` wrappers in model code, `einops`, or outbound runtime network calls.

Run `tests/test_contracts.py` (CPU and `--cuda`) and `scripts/validate_tiny.py` with the ComfyUI Python interpreter after changing math, loading, tiling or quantization scripts. Keep private workstation paths, secrets and machine-tied benchmarks out of published files.
