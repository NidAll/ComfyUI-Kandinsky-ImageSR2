"""Contract, parity, quantization and tiling tests for ComfyUI-Kandinsky-ImageSR2.

Runs on synthetic checkpoints (no model weight downloads). Supports both CPU and
CUDA (via `--cuda`) validation.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
COMFY_ROOT = ROOT.parents[1]
QUANTIZER_ROOT = COMFY_ROOT.parent / "comfyui_quantizer_v2"
for p in (str(ROOT), str(COMFY_ROOT), str(QUANTIZER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

USE_CUDA = "--cuda" in sys.argv
import comfy.options

comfy.options.enable_args_parsing()
sys.argv = [sys.argv[0]] + ([] if USE_CUDA else ["--cpu"])

import comfy.ops
import comfy.quant_ops
from diffusers.models.transformers.transformer_kandinsky import (
    Kandinsky5Attention,
    Kandinsky5FeedForward,
    Kandinsky5Modulation,
    Kandinsky5OutLayer,
    Kandinsky5RoPE3D,
    Kandinsky5VisualEmbeddings,
    fractal_flatten,
    fractal_unflatten,
)

from kandinsky_sr2.integration import (
    KandinskyImageSR2LatentFormat,
    fold_unconverted_modulation_inplace,
    load_model,
)
from kandinsky_sr2.model import (
    DEFAULT_BAKED_TIMESTEPS,
    KandinskyImageSR2Transformer,
    VAE_SCALING_FACTOR,
    build_rope_3d,
)
from kandinsky_sr2.tiling import (
    boundary_aware_window,
    pad_to_min_tile,
    resolve_timestep,
    tile_positions,
    upscale_images,
)
from scripts.quantize import (
    build_folded_bf16_state_dict,
    run_quantized_export,
    verify_protected_tensors,
)


class _ReferenceBakedBlock(nn.Module):
    """Exact copy of KandinskyImageSRBakedBlock from kandinskylab/kandinsky-image-sr."""

    def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int, num_timesteps: int):
        super().__init__()
        self.visual_modulation = Kandinsky5Modulation(time_dim, model_dim, 9)
        self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.self_attention = Kandinsky5Attention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.feed_forward = Kandinsky5FeedForward(model_dim, ff_dim)
        self.register_buffer("xattn_bias_table", torch.randn(num_timesteps, model_dim, dtype=torch.float32) * 0.05)

    def forward(self, visual_embed, time_embed, rope, timestep_indices):
        self_attn_params, _, ff_params = torch.chunk(
            self.visual_modulation(time_embed).unsqueeze(dim=1), 3, dim=-1
        )
        shift, scale, gate = torch.chunk(self_attn_params, 3, dim=-1)
        visual_out = (
            self.self_attention_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()
        ).type_as(visual_embed)
        visual_out = self.self_attention(visual_out, rotary_emb=rope, sparse_params=None)
        visual_embed = (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)

        baked_bias = self.xattn_bias_table.index_select(0, timestep_indices).unsqueeze(1)
        visual_embed = (visual_embed.float() + baked_bias).type_as(visual_embed)

        shift, scale, gate = torch.chunk(ff_params, 3, dim=-1)
        visual_out = (
            self.feed_forward_norm(visual_embed.float()) * (scale.float() + 1.0) + shift.float()
        ).type_as(visual_embed)
        visual_out = self.feed_forward(visual_out)
        return (visual_embed.float() + gate.float() * visual_out.float()).type_as(visual_embed)


class _ReferenceBakedTransformer(nn.Module):
    """Exact copy of KandinskyImageSRBakedTransformer3DModel using installed Diffusers blocks."""

    def __init__(
        self,
        in_visual_dim: int = 16,
        out_visual_dim: int = 16,
        time_dim: int = 64,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        model_dim: int = 256,
        ff_dim: int = 512,
        num_visual_blocks: int = 2,
        axes_dims: tuple[int, int, int] = (32, 48, 48),
        baked_timesteps: tuple[float, ...] = DEFAULT_BAKED_TIMESTEPS,
        baked_latent_size: int = 16,
    ):
        super().__init__()
        head_dim = sum(axes_dims)
        self.baked_timesteps = tuple(float(v) for v in baked_timesteps)
        self.baked_latent_size = baked_latent_size
        self.patch_size = patch_size
        self.visual_embeddings = Kandinsky5VisualEmbeddings(in_visual_dim, model_dim, patch_size)
        self.visual_rope_embeddings = Kandinsky5RoPE3D(axes_dims)
        self.visual_transformer_blocks = nn.ModuleList(
            [
                _ReferenceBakedBlock(model_dim, time_dim, ff_dim, head_dim, len(self.baked_timesteps))
                for _ in range(num_visual_blocks)
            ]
        )
        self.out_layer = Kandinsky5OutLayer(model_dim, time_dim, out_visual_dim, patch_size)
        self.register_buffer("time_embed_table", torch.randn(len(self.baked_timesteps), time_dim, dtype=torch.float32))
        # Populate modulation weights with non-zero random values so folding is rigorously tested!
        for blk in self.visual_transformer_blocks:
            nn.init.normal_(blk.visual_modulation.out_layer.weight, std=0.05)
            nn.init.normal_(blk.visual_modulation.out_layer.bias, std=0.05)
        nn.init.normal_(self.out_layer.modulation.out_layer.weight, std=0.05)
        nn.init.normal_(self.out_layer.modulation.out_layer.bias, std=0.05)

    def forward(self, hidden_states_nchw: torch.Tensor, timestep_idx: int) -> torch.Tensor:
        # Convert NCHW -> [B, 1, H, W, C] like KandinskyImageSRPipeline
        hs = hidden_states_nchw.permute(0, 2, 3, 1).unsqueeze(1)
        bsz, dur, height, width, _ = hs.shape
        t_indices = torch.full((bsz,), timestep_idx, device=hs.device, dtype=torch.long)
        time_embed = self.time_embed_table.index_select(0, t_indices)
        visual_embed = self.visual_embeddings(hs)
        visual_shape = visual_embed.shape[:-1]
        pt, ph, pw = self.patch_size
        rope_pos = (
            torch.arange(dur // pt, device=hs.device),
            torch.arange(height // ph, device=hs.device),
            torch.arange(width // pw, device=hs.device),
        )
        visual_rope = self.visual_rope_embeddings(visual_shape, rope_pos, (1.0, 1.0, 1.0))
        visual_embed, visual_rope = fractal_flatten(visual_embed, visual_rope, visual_shape, block_mask=False)
        for blk in self.visual_transformer_blocks:
            visual_embed = blk(visual_embed, time_embed, visual_rope, t_indices)
        visual_embed = fractal_unflatten(visual_embed, visual_shape, block_mask=False)
        out = self.out_layer(visual_embed, None, time_embed)
        return out.squeeze(1).permute(0, 3, 1, 2)


def _export_sharded_reference(ref_model: _ReferenceBakedTransformer, root_dir: Path) -> Path:
    tf_dir = root_dir / "transformer"
    tf_dir.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu().contiguous() for k, v in ref_model.state_dict().items()}
    # Cast block linears to BF16 while keeping modulation & tables in FP32 like HF release
    for k in list(sd.keys()):
        if not any(tag in k for tag in ("modulation", "time_embed_table", "xattn_bias_table")):
            sd[k] = sd[k].to(torch.bfloat16)
    keys = list(sd.keys())
    mid = len(keys) // 2
    save_file({k: sd[k] for k in keys[:mid]}, str(tf_dir / "diffusion_pytorch_model-00001-of-00002.safetensors"))
    save_file({k: sd[k] for k in keys[mid:]}, str(tf_dir / "diffusion_pytorch_model-00002-of-00002.safetensors"))
    cfg = {
        "in_visual_dim": 16,
        "out_visual_dim": 16,
        "time_dim": int(ref_model.time_embed_table.shape[1]),
        "patch_size": list(ref_model.patch_size),
        "model_dim": int(ref_model.visual_embeddings.in_layer.out_features),
        "ff_dim": int(ref_model.visual_transformer_blocks[0].feed_forward.in_layer.out_features),
        "num_visual_blocks": len(ref_model.visual_transformer_blocks),
        "axes_dims": [32, 48, 48],
        "baked_timesteps": list(ref_model.baked_timesteps),
        "baked_latent_size": ref_model.baked_latent_size,
    }
    (tf_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    return tf_dir


class _FakeVAE:
    """Deterministic identity-like mock VAE verifying scaling=0.3611 without shift=0.1159."""

    def __init__(self, latent_size: int = 16):
        self.latent_size = latent_size
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, image_bhwc: torch.Tensor) -> torch.Tensor:
        self.encode_calls += 1
        # Downsample 8x -> 16 channels deterministically
        x = image_bhwc.permute(0, 3, 1, 2).float()
        pooled = F.avg_pool2d(x, kernel_size=8, stride=8)
        return pooled.repeat(1, 6, 1, 1)[:, :16].contiguous()

    def decode(self, latent_nchw: torch.Tensor) -> torch.Tensor:
        self.decode_calls += 1
        rgb = latent_nchw[:, :3].float()
        up = F.interpolate(rgb, scale_factor=8, mode="nearest")
        return up.permute(0, 2, 3, 1).contiguous()


class KandinskyImageSR2Contracts(unittest.TestCase):
    def test_latent_format_uses_scaling_only_no_shift(self):
        fmt = KandinskyImageSR2LatentFormat()
        z = torch.tensor([1.0, -2.0, 0.5])
        z_in = fmt.process_in(z)
        self.assertTrue(torch.allclose(z_in, z * VAE_SCALING_FACTOR, atol=1e-7))
        self.assertTrue(torch.allclose(fmt.process_out(z_in), z, atol=1e-6))

    def test_timestep_resolution_and_validation(self):
        self.assertAlmostEqual(resolve_timestep(2, 4, 0.0, DEFAULT_BAKED_TIMESTEPS), 0.15)
        self.assertAlmostEqual(resolve_timestep(4, 4, 0.0, DEFAULT_BAKED_TIMESTEPS), 0.244)
        self.assertAlmostEqual(resolve_timestep(4, 0, 0.0, DEFAULT_BAKED_TIMESTEPS), 0.17)
        self.assertAlmostEqual(resolve_timestep(4, 8, 0.0, DEFAULT_BAKED_TIMESTEPS), 0.38)
        self.assertAlmostEqual(resolve_timestep(4, 4, 0.21, DEFAULT_BAKED_TIMESTEPS), 0.21)
        with self.assertRaises(ValueError):
            resolve_timestep(4, 4, 0.12345, DEFAULT_BAKED_TIMESTEPS)

    def test_tiling_math_and_hanning_boundaries(self):
        self.assertEqual(tile_positions(100, 256, 192), [0])
        self.assertEqual(tile_positions(256, 256, 192), [0])
        self.assertEqual(tile_positions(500, 256, 192), [0, 192, 244])
        img = torch.randn(1, 3, 100, 300)
        padded, oh, ow = pad_to_min_tile(img, 256)
        self.assertEqual((oh, ow), (100, 300))
        self.assertEqual(tuple(padded.shape), (1, 3, 256, 300))
        win = boundary_aware_window(64, 64, top=True, bottom=True, left=True, right=True)
        self.assertTrue(torch.equal(win, torch.ones(64, 64)))
        win_interior = boundary_aware_window(64, 64, top=False, bottom=False, left=False, right=False)
        self.assertAlmostEqual(float(win_interior[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(win_interior[32, 32]), 1.0, places=6)

    def test_rope_matches_diffusers_kandinsky5_exact(self):
        diff_rope = Kandinsky5RoPE3D((32, 48, 48))
        pos = (torch.arange(1), torch.arange(8), torch.arange(8))
        expected = diff_rope((1, 1, 8, 8), pos, (1.0, 1.0, 1.0)).flatten(1, 3)
        actual = build_rope_3d(1, 8, 8, axes_dims=(32, 48, 48), scale_factor=(1.0, 1.0, 1.0))
        self.assertEqual(tuple(actual.shape), tuple(expected.shape))
        self.assertLess((actual - expected).abs().max().item(), 1e-6)

    def test_diffusers_parity_unconverted_folded_fused_and_quantized(self):
        torch.manual_seed(42)
        ref = _ReferenceBakedTransformer(
            model_dim=256,
            ff_dim=512,
            time_dim=64,
            num_visual_blocks=2,
            axes_dims=(32, 48, 48),
            baked_latent_size=16,
        ).eval()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            tf_dir = _export_sharded_reference(ref, tmp)

            # 1. Also save an unconverted single-file checkpoint to test auto-folding on load
            unconverted_path = tmp / "unconverted.safetensors"
            unconv_sd = {}
            for shard in sorted(tf_dir.glob("*.safetensors")):
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for k in f.keys():
                        unconv_sd[k] = f.get_tensor(k)
            save_file(unconv_sd, str(unconverted_path), metadata={"config": (tf_dir / "config.json").read_text()})

            # 2. Build folded + fused-QKV BF16, INT8 ConvRot (+MSE), and W4A8 via scripts/quantize.py
            bf16_path = tmp / "model-bf16.safetensors"
            int8_path = tmp / "model-int8-convrot.safetensors"
            w4a8_path = tmp / "model-w4a8.safetensors"

            shards = sorted(tf_dir.glob("*.safetensors"))
            cfg = json.loads((tf_dir / "config.json").read_text())
            tensors, meta, stats = build_folded_bf16_state_dict(shards, cfg, fuse_qkv=True)
            self.assertLess(stats["mod_fold_max_diff"], 1e-6)
            save_file(tensors, str(bf16_path), metadata=meta)

            dev = "cuda:0" if (USE_CUDA and torch.cuda.is_available()) else "cpu"
            int8_rep = run_quantized_export(
                bf16_path, int8_path, mode="int8_convrot", devices=[dev], mse_scales=True, error_threshold=0.02
            )
            w4a8_rep = run_quantized_export(
                bf16_path, w4a8_path, mode="w4a8", devices=[dev], w4_group_size=16, error_threshold=0.12
            )
            self.assertEqual(int8_rep["quantized_layers"], 8)  # 2 blocks x 4 linears
            self.assertEqual(w4a8_rep["quantized_layers"], 8)
            self.assertGreater(verify_protected_tensors(bf16_path, int8_path), 0)
            self.assertGreater(verify_protected_tensors(bf16_path, w4a8_path), 0)

            # 3. Compare Diffusers reference vs Native (unconverted, folded BF16, INT8 ConvRot, W4A8)
            exec_dev = torch.device(dev)
            x_in = torch.randn(1, 16, 16, 16, dtype=torch.bfloat16, device=exec_dev)
            t_idx = 12  # 0.244

            ref_dev = ref.to(device=exec_dev)
            for name, p in ref_dev.named_parameters():
                if not any(tag in name for tag in ("modulation", "time_embed_table", "xattn_bias_table")):
                    p.data = p.data.to(torch.bfloat16)
            with torch.no_grad():
                ref_out = ref_dev(x_in, t_idx).float()

            for label, ckpt_path, min_cos, expect_quant in [
                ("unconverted_auto_fold", unconverted_path, 0.999, False),
                ("folded_fused_bf16", bf16_path, 0.999, False),
                ("int8_convrot_mse", int8_path, 0.99, True),
                ("w4a8_g16", w4a8_path, 0.95, True),
            ]:
                patcher = load_model(ckpt_path, compute_dtype=torch.bfloat16, fast_gelu_fusion=False)
                dit = patcher.model.diffusion_model.to(exec_dev)
                if expect_quant:
                    q_count = sum(
                        1
                        for m in dit.modules()
                        if isinstance(m, comfy.ops.MixedPrecisionOp)
                        and isinstance(m.weight, comfy.quant_ops.QuantizedTensor)
                    )
                    self.assertEqual(q_count, 8, f"{label}: expected 8 QuantizedTensor linears")
                    # Boundary projections stay dense
                    self.assertFalse(isinstance(dit.visual_embeddings.in_layer.weight, comfy.quant_ops.QuantizedTensor))
                    self.assertFalse(isinstance(dit.out_layer.out_layer.weight, comfy.quant_ops.QuantizedTensor))

                t_tensor = torch.tensor([t_idx], device=exec_dev, dtype=torch.long)
                with torch.no_grad():
                    out = dit(x_in, t_tensor).float()
                self.assertTrue(torch.isfinite(out).all(), f"{label}: non-finite output")
                cos = F.cosine_similarity(ref_out.flatten(), out.flatten(), dim=0).item()
                self.assertGreater(cos, min_cos, f"{label}: cosine {cos:.6f} < {min_cos}")

                # Also verify fast_gelu_fusion on BF16 and INT8
                if label in ("folded_fused_bf16", "int8_convrot_mse"):
                    with torch.no_grad():
                        out_fast = dit(x_in, t_tensor, transformer_options={"fast_gelu_fusion": True}).float()
                    cos_fast = F.cosine_similarity(out.flatten(), out_fast.flatten(), dim=0).item()
                    self.assertGreater(cos_fast, 0.999, f"{label} fast_gelu cosine {cos_fast:.6f}")

            # 4. Verify 3-stage tiled runner end-to-end across all vae_decode_modes (including odd dimensions!)
            patcher = load_model(int8_path, compute_dtype=torch.bfloat16)
            for mode, exp_dec in [("fast_latent_blend", 1), ("fast_pixel_blend", 4), ("exact_bf16_pixel_blend", 4)]:
                vae = _FakeVAE(latent_size=16)
                # baked_latent_size=16 -> tile_size=128 -> for 4x upscale lq_tile=32. Use odd 47x39 input -> 2x2=4 tiles!
                img_in = torch.rand(1, 47, 39, 3, dtype=torch.float32)
                out_img = upscale_images(
                    patcher, vae, img_in, upscale_factor=4, creativity=4,
                    overlap=0.25, tile_batch_size=2, vae_decode_mode=mode,
                )
                self.assertEqual(tuple(out_img.shape), (1, 188, 156, 3))
                self.assertEqual(vae.encode_calls, 4)
                self.assertEqual(vae.decode_calls, exp_dec)
                self.assertTrue(torch.isfinite(out_img).all())

    def test_kaggle_notebook_structure_syntax_and_hygiene(self):
        nb_path = ROOT / "notebooks" / "kaggle_quantize_and_upload.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 8)
        full_text = nb_path.read_text(encoding="utf-8")
        import re
        self.assertIsNone(re.search(r"/(home|Users)/[A-Za-z0-9._-]+/", full_text))
        self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{20,}\b", full_text))
        for idx, cell in enumerate(code_cells):
            src = "".join(cell["source"])
            ast.parse(src, filename=f"cell_{idx}")


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
