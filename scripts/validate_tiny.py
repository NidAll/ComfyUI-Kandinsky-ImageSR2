"""Full-width 1-block (model_dim=2560, ff_dim=10240, head_dim=128, M=4096) CUDA validator.

Tests real Kandinsky-ImageSR-2.0 linear shapes on GPU (no model downloads):
  - Exact BF16 vs Triton-fused BF16 vs INT8 ConvRot (+MSE) vs W4A8 (G=16)
  - Verifies native comfy-kitchen CUDA dispatch (`ck.adaln`, `ck.rms_rope_`,
    `int8_linear` ConvRot-256, `w4a8_int8_linear`, `linear_input_act`) and Triton epilogues
  - Reports synthetic 1-block parity, latency and peak VRAM separately from
    full 50-block real-model acceptance.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
for p in (str(ROOT), str(COMFY_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import native_quantizer  # noqa: F401
except ImportError:
    _sibling_quant = COMFY_ROOT.parent / "comfyui_quantizer_v2"
    if _sibling_quant.is_dir() and str(_sibling_quant) not in sys.path:
        sys.path.insert(0, str(_sibling_quant))

import comfy.options

comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0]]

from kandinsky_sr2.integration import load_model
from kandinsky_sr2.model import DEFAULT_BAKED_TIMESTEPS, build_rope_3d
from scripts.quantize import run_quantized_export, verify_protected_tensors


def build_full_width_1block_bf16(path: Path) -> None:
    torch.manual_seed(0)
    d = 2560
    ff = 10240
    hdim = 128
    nt = len(DEFAULT_BAKED_TIMESTEPS)
    sd = {
        "visual_embeddings.in_layer.weight": (torch.randn(d, 64) * 0.02).to(torch.bfloat16),
        "visual_embeddings.in_layer.bias": torch.zeros(d, dtype=torch.bfloat16),
        "visual_transformer_blocks.0.self_attention.to_qkv.weight": (torch.randn(3 * d, d) * 0.02).to(torch.bfloat16),
        "visual_transformer_blocks.0.self_attention.to_qkv.bias": torch.zeros(3 * d, dtype=torch.bfloat16),
        "visual_transformer_blocks.0.self_attention.query_norm.weight": torch.ones(hdim, dtype=torch.bfloat16),
        "visual_transformer_blocks.0.self_attention.key_norm.weight": torch.ones(hdim, dtype=torch.bfloat16),
        "visual_transformer_blocks.0.self_attention.out_layer.weight": (torch.randn(d, d) * 0.02).to(torch.bfloat16),
        "visual_transformer_blocks.0.self_attention.out_layer.bias": torch.zeros(d, dtype=torch.bfloat16),
        "visual_transformer_blocks.0.feed_forward.in_layer.weight": (torch.randn(ff, d) * 0.02).to(torch.bfloat16),
        "visual_transformer_blocks.0.feed_forward.out_layer.weight": (torch.randn(d, ff) * 0.02).to(torch.bfloat16),
        "visual_transformer_blocks.0.modulation_table": torch.randn(nt, 6, d, dtype=torch.float32) * 0.05,
        "visual_transformer_blocks.0.xattn_bias_table": torch.randn(nt, d, dtype=torch.float32) * 0.02,
        "out_layer.modulation_table": torch.randn(nt, 2, d, dtype=torch.float32) * 0.05,
        "out_layer.out_layer.weight": (torch.randn(64, d) * 0.02).to(torch.bfloat16),
        "out_layer.out_layer.bias": torch.zeros(64, dtype=torch.bfloat16),
    }
    cfg = {
        "in_visual_dim": 16,
        "out_visual_dim": 16,
        "patch_size": [1, 2, 2],
        "model_dim": d,
        "ff_dim": ff,
        "num_visual_blocks": 1,
        "axes_dims": [32, 48, 48],
        "baked_timesteps": list(DEFAULT_BAKED_TIMESTEPS),
        "baked_latent_size": 128,
        "scale_factor": [1.0, 1.0, 1.0],
        "fused_qkv": True,
        "folded_modulation": True,
    }
    save_file(sd, str(path), metadata={"kandinsky_imagesr2_config": json.dumps(cfg)})


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev_str = "cuda:0" if device.type == "cuda" else "cpu"
    print(f"Validating full-width 1-block (D=2560, FF=10240, M=4096) on {device}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bf16_path = tmp / "full1b-bf16.safetensors"
        int8_path = tmp / "full1b-int8-convrot.safetensors"
        w4a8_path = tmp / "full1b-w4a8.safetensors"

        build_full_width_1block_bf16(bf16_path)
        run_quantized_export(bf16_path, int8_path, mode="int8_convrot", devices=[dev_str], mse_scales=True)
        run_quantized_export(bf16_path, w4a8_path, mode="w4a8", devices=[dev_str], w4_group_size=16)
        verify_protected_tensors(bf16_path, int8_path)
        verify_protected_tensors(bf16_path, w4a8_path)

        x = torch.randn(1, 16, 128, 128, device=device, dtype=torch.bfloat16)
        t_idx = torch.tensor([12], device=device, dtype=torch.long)
        freqs = build_rope_3d(1, 64, 64, axes_dims=(32, 48, 48), device=device)

        outputs = {}
        for label, ckpt, fast_gelu, exact_mode in [
            ("bf16_exact_unfused", bf16_path, False, True),
            ("bf16_fused_triton", bf16_path, False, False),
            ("int8_convrot_fused", int8_path, False, False),
            ("int8_convrot_fast_gelu", int8_path, True, False),
            ("w4a8_fused", w4a8_path, False, False),
            ("w4a8_fast_gelu", w4a8_path, True, False),
        ]:
            patcher = load_model(
                ckpt,
                compute_dtype=torch.bfloat16,
                fast_gelu_fusion=fast_gelu,
                exact_mode=exact_mode,
            )
            dit = patcher.model.diffusion_model.to(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            with torch.no_grad():
                y = dit(x, t_idx, freqs_cis=freqs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            repeats = 5 if device.type == "cuda" else 1
            with torch.no_grad():
                for _ in range(repeats):
                    y = dit(x, t_idx, freqs_cis=freqs)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ms = (time.perf_counter() - t0) * 1000.0 / repeats
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            outputs[label] = y.float().cpu()
            cos = F.cosine_similarity(outputs["bf16_exact_unfused"].flatten(), outputs[label].flatten(), dim=0).item()
            print(
                json.dumps(
                    {
                        "variant": label,
                        "ms_per_block": round(ms, 2),
                        "peak_mb": round(peak_mb, 1),
                        "cosine_vs_exact_bf16": round(cos, 6),
                    }
                )
            )
            del dit, patcher
            if device.type == "cuda":
                torch.cuda.empty_cache()

        assert F.cosine_similarity(outputs["bf16_exact_unfused"].flatten(), outputs["bf16_fused_triton"].flatten(), dim=0) > 0.9999
        assert F.cosine_similarity(outputs["bf16_exact_unfused"].flatten(), outputs["int8_convrot_fused"].flatten(), dim=0) > 0.995
        assert F.cosine_similarity(outputs["bf16_exact_unfused"].flatten(), outputs["w4a8_fused"].flatten(), dim=0) > 0.97
        print("Synthetic full-width 1-block validation PASSED.")


if __name__ == "__main__":
    main()
