# Inspiration

## Video upscaling from keyframes (2026-12-30)

- [DeltaStyle](https://arxiv.org/abs/2611.35664) (arXiv 2611.35664): reuses what a model adds to a keyframe on the frames after it.
  - **Borrowed:** the idea of carrying the residual (upscaled minus plain input), and blending toward the next keyframe. No code was used.
  - **Claimed there:** errors gather at keyframe boundaries, and blending toward the next keyframe halves the jump. It does not handle scene cuts.
  - **Reproduced here (synthetic clips):** carried detail lands closer to the true high-resolution frame than bicubic, and flickers less than running the model on each frame.
  - **Added here:** detail warped from both keyframes, a check that rejects wrong motion, and keyframe spacing that shrinks when the motion cannot be followed.
- [Lucas-Kanade optical flow](https://en.wikipedia.org/wiki/Lucas%E2%80%93Kanade_method) (textbook method): written in PyTorch, so no OpenCV or flow model is needed.
