# NeRF Experiments — Results Status

No reproducible NeRF training or rendering benchmark is currently available in this repository.

## Previous figures

Earlier versions of this file listed FPS, PSNR, GPU-memory and temporal-consistency figures for RTX and Jetson devices. The current source does not contain a working ray-sampling and volume-rendering pipeline, and no run logs, checkpoints, dataset split or hardware measurements are included. Those figures are therefore not supported by the current project and should not be cited as measured results.

## Current implementation

- Static NeRF MLP: predicts RGB and density from position and viewing direction.
- DynamicNeRF-style head: predicts a 3D displacement vector from position and time.
- Dataset loader: not implemented; it now raises an explicit error instead of returning random data.
- Trainer: not implemented beyond the class scaffold; it raises an explicit error rather than reporting zero-loss training.
- Reconstruction web app: upload/session interface only; no model training or rendering is connected.

## What a valid experiment needs

A future result should record:
- Dataset and scene, including train/test views.
- Camera intrinsics and pose handling.
- Ray samples per batch and volume-rendering settings.
- Model size, optimizer, learning rate and training steps.
- GPU/CPU model, driver and framework versions.
- PSNR/SSIM and rendering time, with repeated runs where appropriate.

Until those pieces are implemented and run, performance fields should remain blank.
