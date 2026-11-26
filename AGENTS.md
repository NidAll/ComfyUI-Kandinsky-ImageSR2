# Native Kandinsky ImageSR 2.0 owner

Keep runtime implementation, nodes, workflows, conversion scripts, notebooks and tests in this package. Do not edit ComfyUI core and do not monkey-patch `comfy.model_detection` or `comfy.supported_models`.

Use native ComfyUI V3 `comfy_api.latest` nodes, `comfy.ops.mixed_precision_ops`, `CoreModelPatcher` with `fast_disk`, `comfy.quant_ops.ck.adaln` (`eps=1e-5`), in-place `comfy.quant_ops.ck.rms_rope_`, `comfy.ops.linear_input_act` fused residual/activation epilogues, and opaque `ComfyAttention` / `AttentionTensorContainer` / `optimized_attention`.

Preserve the upstream numerical contracts:
- FLUX.1 VAE `AutoencoderKL` mode latents are scaled by `scaling_factor = 0.3611` ONLY — do NOT apply `shift_factor = 0.1159`.
- Keep FLUX.1 VAE resident (`force_full_load=True`) for Stage 1 and Stage 3. Keep `fused_norm=False` on the Encoder (stress testing showed `strip_down` edge drift); enable `fused_norm=True` + `ck.fp16_conv3d` only on the Decoder inside a `try/finally` context that restores all flags/dtypes and retries non-finite outputs in BF16.
- `LayerNorm` uses `eps = 1e-5`; QK `RMSNorm` uses `torch.finfo(torch.float32).eps`.
- Baked zero-text modulation tables (`modulation_table`, `xattn_bias_table`) stay in FP32; boundary projections (`visual_embeddings`, `out_layer`), QK norms, and biases remain at source precision.
- Both folded+fused-QKV native checkpoints (`bf16`, `int8-convrot`, `w4a8`) and raw unconverted HF/single-file checkpoints (auto-folded on load) must remain loadable.
- Do not add persistent model-owned tensor caches, `torch.no_grad` / `torch.inference_mode` wrappers in model code, `einops`, or outbound runtime network calls.

Run `tests/test_contracts.py` (CPU and CUDA modes) and `scripts/validate_tiny.py` with the ComfyUI Python interpreter after changing math, loading, tiling or quantization scripts. Keep private workstation paths, secrets and machine-tied benchmarks out of published files.
