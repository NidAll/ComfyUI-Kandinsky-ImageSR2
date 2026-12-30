"""Video upscaling tests on moving synthetic textures (no video files or model weights). Pass --cuda for the GPU."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_contracts import (
    USE_CUDA,
    _FakeVAE,
    _make_synthetic_folded_bf16_checkpoint,
    _make_synthetic_upstream_flash_checkpoint,
)

import torch
import torch.nn.functional as F

import folder_paths
from comfy_api.latest import InputImpl, Types
from kandinsky_sr2.integration import load_model
from kandinsky_sr2.nodes import KandinskyImageSR2VideoUpscale
from kandinsky_sr2.tiling import _flash_reference
from kandinsky_sr2.video import estimate_flow, upscale_frames

DEVICE = torch.device("cuda" if USE_CUDA else "cpu")


def _pan(count: int, step: int, seed: int = 0, height: int = 128, width: int = 192) -> torch.Tensor:
    """A ``[N, H, W, 3]`` crop sliding ``step`` pixels per frame over a texture with coarse and fine detail."""
    rng = torch.Generator().manual_seed(seed)
    size = (height, width + step * count)
    texture = sum(
        weight * F.interpolate(torch.rand(1, 3, size[0] // cell, size[1] // cell, generator=rng), size=size, mode="bicubic")
        for cell, weight in ((16, 0.6), (4, 0.3), (2, 0.1))
    )
    texture = texture.clamp(0, 1)[0].movedim(0, -1)
    return torch.stack([texture[:, step * i : step * i + width] for i in range(count)])


def _keyframes(frames: torch.Tensor, interval: int = 8) -> list[int]:
    def bicubic(frame: torch.Tensor) -> torch.Tensor:
        return _flash_reference(frame.movedim(-1, 1), 2).movedim(1, -1)

    flags = [is_key for _, is_key in upscale_frames(bicubic, frames, 2, interval, DEVICE)]
    assert len(flags) == len(frames)
    return [i for i, is_key in enumerate(flags) if is_key]


class KandinskyImageSR2Video(unittest.TestCase):
    def test_flow_recovers_a_known_shift(self):
        frames = _pan(2, 6).movedim(-1, 1).to(DEVICE)
        flow = estimate_flow(frames[1:], frames[:1])[..., 16:-16, 16:-16]
        self.assertLess(float((flow - flow.new_tensor([6.0, 0.0]).view(1, 2, 1, 1)).abs().mean()), 0.1)

    def test_keyframes_follow_the_motion(self):
        still = _pan(1, 0).expand(18, -1, -1, -1)
        cases = {
            "still": (still, 8, [0, 8, 16, 17]),
            "slow pan": (_pan(17, 2), 8, [0, 8, 16]),
            "cut": (torch.cat((still[:5], _pan(1, 0, seed=1).expand(12, -1, -1, -1))), 8, [0, 8, 16]),
            "unrelated frames": (torch.cat([_pan(1, 0, seed=i) for i in range(4)]), 8, [0, 1, 2, 3]),
            "every frame": (still[:4], 1, [0, 1, 2, 3]),
            "one frame": (still[:1], 8, [0]),
        }
        for name, (frames, interval, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(_keyframes(frames, interval), expected)

    def test_detail_is_carried_and_never_crosses_a_cut(self):
        # The "model" returns the true high-resolution frame, so any error comes from carrying its detail.
        truth = torch.cat((_pan(5, 2, height=256, width=384), _pan(4, 2, seed=1, height=256, width=384)))
        frames = F.avg_pool2d(truth.movedim(-1, 1), 2).movedim(1, -1)
        calls = []

        def model(frame: torch.Tensor) -> torch.Tensor:
            calls.append(next(i for i in range(len(frames)) if torch.equal(frames[i], frame[0])))
            return truth[calls[-1]][None]

        for i, (frame, is_key) in enumerate(upscale_frames(model, frames, 2, 8, DEVICE)):
            error = (frame.cpu() - truth[i]).square().mean()
            bicubic = _flash_reference(frames[i : i + 1].movedim(-1, 1), 2)[0].movedim(0, -1)
            with self.subTest(frame=i):
                self.assertLess(float(error), 1e-9 if is_key else 0.5 * float((bicubic - truth[i]).square().mean()))
        self.assertEqual(calls, [0, 8])

    def test_node_keeps_audio_rate_and_length_and_cleans_up(self):
        self.assertEqual(KandinskyImageSR2VideoUpscale.define_schema().inputs[0].get_io_type(), "VIDEO")
        audio = {"waveform": torch.sin(torch.arange(22050) * 0.05).mul(0.2).expand(1, 2, -1), "sample_rate": 44100}
        previous = folder_paths.get_temp_directory()
        with tempfile.TemporaryDirectory() as tmpdir:
            folder_paths.set_temp_directory(tmpdir)
            try:
                # Encoders need even sides, so 1x drops the last row and column of an odd-sized clip.
                for make_checkpoint, factor, (height, width), size in (
                    (_make_synthetic_folded_bf16_checkpoint, "2", (64, 96), (192, 128)),
                    (_make_synthetic_upstream_flash_checkpoint, "1", (63, 95), (94, 62)),
                ):
                    checkpoint = Path(tmpdir) / f"{make_checkpoint.__name__}.safetensors"
                    make_checkpoint(checkpoint)
                    model = load_model(checkpoint, compute_dtype=torch.bfloat16)
                    frames = _pan(12, 1, height=height, width=width)
                    video = InputImpl.VideoFromComponents(
                        Types.VideoComponents(images=frames, audio=audio, frame_rate=Fraction(24))
                    )
                    with self.subTest(model=make_checkpoint.__name__, factor=factor):
                        out = KandinskyImageSR2VideoUpscale.execute(video, model, _FakeVAE(), upscale_factor=factor)[0]
                        self.assertEqual(out.get_dimensions(), size)
                        self.assertEqual((out.get_frame_count(), out.get_frame_rate()), (12, 24))
                        waveform = out.get_components().audio["waveform"]
                        self.assertEqual(waveform.shape[1], 2)
                        self.assertAlmostEqual(waveform.shape[2] / 44100, 0.5, delta=0.05)

                class _FailingVAE(_FakeVAE):
                    def decode(self, latent):
                        if self.decode_calls:
                            raise RuntimeError("decode failed")
                        return super().decode(latent)

                saved = set(Path(tmpdir).rglob("*.mp4"))
                self.assertEqual(len(saved), 2)
                with self.assertRaisesRegex(RuntimeError, "decode failed"):
                    KandinskyImageSR2VideoUpscale.execute(video, model, _FailingVAE())
                self.assertEqual(set(Path(tmpdir).rglob("*.mp4")), saved, "a failed run must not leave a partial file")
            finally:
                folder_paths.set_temp_directory(previous)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
