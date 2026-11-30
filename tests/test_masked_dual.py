"""Synthetic CPU & --cuda contract tests for KandinskyImageSR2MaskedDualUpscale."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

COMFY_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import comfy.model_patcher
from kandinsky_sr2.model import DEFAULT_BAKED_TIMESTEPS, KandinskyImageSR2Transformer
from kandinsky_sr2.nodes_masked_dual import (
    _blend_base_and_protect_pixel,
    prepare_protect_masks,
    upscale_images_masked_dual,
)
from kandinsky_sr2.tiling import upscale_images


class TinyMockVAE:
    """Deterministic 8x 16-channel mock VAE for fast weight-free parity testing."""

    latent_channels = 16
    downscale_ratio = 8
    upscale_ratio = 8

    def encode(self, pixels_bhwc: torch.Tensor) -> torch.Tensor:
        x = pixels_bhwc.permute(0, 3, 1, 2).float()
        ds = F.avg_pool2d(x, kernel_size=8, stride=8)
        return ds.repeat(1, 6, 1, 1)[:, :16].contiguous()

    def decode(self, latents_nchw: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(latents_nchw[:, :3].float(), scale_factor=8, mode="nearest")
        return up.permute(0, 2, 3, 1).clamp(0.0, 1.0).contiguous()


class TinyDeterministicDiT(KandinskyImageSR2Transformer):
    """Subclass returning deterministic timestep-dependent residual so base vs protect are distinguishable."""

    def __init__(self, baked_latent_size: int = 8):
        nn.Module.__init__(self)
        self.in_visual_dim = 16
        self.out_visual_dim = 16
        self.patch_size = (1, 2, 2)
        self.axes_dims = (4, 6, 6)
        self.scale_factor = (1.0, 1.0, 1.0)
        self.baked_latent_size = baked_latent_size
        self.baked_timesteps = DEFAULT_BAKED_TIMESTEPS
        self.dummy = nn.Parameter(torch.zeros(1))

    def resolve_timestep_index(self, timestep: float) -> int:
        for i, v in enumerate(self.baked_timesteps):
            if abs(v - timestep) <= 1e-6:
                return i
        raise ValueError(timestep)

    def forward(self, x, timestep_index, freqs_cis=None, transformer_options=None):
        # Deterministic shift proportional to timestep index.
        scale = (timestep_index.float().view(-1, 1, 1, 1) + 1.0) * 0.05
        return torch.ones_like(x) * scale


class TinyWrapperModel(nn.Module):
    def __init__(self, dit: TinyDeterministicDiT):
        super().__init__()
        self.diffusion_model = dit

    def get_dtype_inference(self):
        return torch.float32

    def memory_required(self, shape):
        return 1 << 20


def _make_patcher(device: torch.device):
    dit = TinyDeterministicDiT(baked_latent_size=8)  # tile_size = 64 px, lq_tile = 16 (4x) or 32 (2x)
    wrapper = TinyWrapperModel(dit)
    patcher = comfy.model_patcher.CoreModelPatcher(wrapper, load_device=device, offload_device=torch.device("cpu"))
    return patcher


def run_tests(device: torch.device) -> None:
    patcher = _make_patcher(device)
    vae = TinyMockVAE()
    torch.manual_seed(42)
    img = torch.rand((1, 40, 40, 3), dtype=torch.float32)

    # 1. Empty / missing mask -> bit-identical to upscale_images at creativity_base
    ref_base = upscale_images(patcher, vae, img, upscale_factor=4, creativity=6, overlap=0.25)
    out_none, st_none = upscale_images_masked_dual(
        patcher, vae, img, upscale_factor=4, protect_mask=None, creativity_base=6, creativity_protect=2, feather_px=24
    )
    assert torch.equal(ref_base, out_none), "None mask must be bit-identical to single-pass base."
    assert st_none["protect_tiles"] == 0 and st_none["mixed_tiles"] == 0

    zero_mask = torch.zeros((1, 40, 40), dtype=torch.float32)
    out_zero, _ = upscale_images_masked_dual(
        patcher, vae, img, upscale_factor=4, protect_mask=zero_mask, creativity_base=6, creativity_protect=2, feather_px=24
    )
    assert torch.equal(ref_base, out_zero), "All-zero mask must be bit-identical to single-pass base."

    # 2. Full 1.0 mask WITH feather_px=24 -> replicate padding keeps edges at 1.0, skips t_base, bit-identical to protect!
    ref_prot = upscale_images(patcher, vae, img, upscale_factor=4, creativity=2, overlap=0.25)
    full_mask = torch.ones((1, 40, 40), dtype=torch.float32)
    out_full, st_full = upscale_images_masked_dual(
        patcher, vae, img, upscale_factor=4, protect_mask=full_mask, creativity_base=6, creativity_protect=2, feather_px=24
    )
    assert st_full["base_tiles"] == 0 and st_full["mixed_tiles"] == 0, f"Full mask leaked edge tiles: {st_full}"
    assert torch.equal(ref_prot, out_full), "Full 1.0 mask must be bit-identical to single-pass protect."

    # 3. Direct zero-weight blend guard test: protect_only tile with m=0.9995 & base_w=0 must have zero black-blend error
    prot_rgb = torch.full((1, 16, 16, 3), 0.8)
    base_rgb = torch.zeros((1, 16, 16, 3))
    base_w = torch.zeros((1, 16, 16, 1))
    prot_w = torch.ones((1, 16, 16, 1))
    m_9995 = torch.full((16, 16), 0.9995)
    blended = _blend_base_and_protect_pixel(base_rgb, base_w, prot_rgb, prot_w, m_9995)
    assert torch.isfinite(blended).all()
    assert float((blended - prot_rgb).abs().max().item()) < 1e-6, "Zero-weight base pixel bled into protect_only tile!"

    # 4. Partial mask parity vs two-call baseline (both fast_pixel_blend and fast_latent_blend)
    partial_mask = torch.zeros((1, 40, 40), dtype=torch.float32)
    partial_mask[:, 12:28, 12:28] = 1.0
    for mode in ("fast_pixel_blend", "fast_latent_blend"):
        out_dual, st_dual = upscale_images_masked_dual(
            patcher,
            vae,
            img,
            upscale_factor=4,
            protect_mask=partial_mask,
            creativity_base=6,
            creativity_protect=2,
            feather_px=8,
            overlap=0.25,
            vae_decode_mode=mode,
        )
        assert out_dual.shape == (1, 160, 160, 3)
        assert torch.isfinite(out_dual).all()
        assert st_dual["mixed_tiles"] + st_dual["protect_tiles"] > 0
        if mode == "fast_pixel_blend":
            m_up = prepare_protect_masks(partial_mask, 1, 160, 160, feather_px=8)[0][None, :, :, None]
            expected = ref_base * (1.0 - m_up) + ref_prot * m_up
            mad = float((out_dual - expected).abs().mean().item())
            assert mad < 1e-5, f"fast_pixel_blend dual MAD too high: {mad}"

    # 5. Batch B=2 with distinct per-image masks + JSON stats check
    img_b2 = torch.rand((2, 40, 40, 3), dtype=torch.float32)
    mask_b2 = torch.zeros((2, 40, 40), dtype=torch.float32)
    mask_b2[0, 5:15, 5:15] = 1.0
    mask_b2[1, 20:38, 20:38] = 1.0
    out_b2, st_b2 = upscale_images_masked_dual(
        patcher, vae, img_b2, upscale_factor=2, protect_mask=mask_b2, creativity_base=6, creativity_protect=2, feather_px=4
    )
    assert out_b2.shape == (2, 80, 80, 3)
    assert torch.isfinite(out_b2).all()
    parsed = json.loads(json.dumps(st_b2))
    assert parsed["total_tiles"] == parsed["base_tiles"] + parsed["protect_tiles"] + parsed["mixed_tiles"]

    # 6. x1 native-resolution enhancement keeps the input size and uses the x1 presets.
    out_x1, st_x1 = upscale_images_masked_dual(
        patcher, vae, img_b2, upscale_factor=1, protect_mask=mask_b2, creativity_base=6, creativity_protect=2, feather_px=4
    )
    assert out_x1.shape == (2, 40, 40, 3)
    assert torch.isfinite(out_x1).all()
    assert abs(st_x1["t_base"] - 0.086) < 1e-6 and abs(st_x1["t_protect"] - 0.025) < 1e-6, st_x1
    try:
        upscale_images_masked_dual(patcher, vae, img_b2, upscale_factor=3)
    except ValueError:
        pass
    else:
        raise AssertionError("upscale_factor=3 must be rejected")

    print(f"test_masked_dual PASSED on {device} (stats={st_b2})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    run_tests(dev)
