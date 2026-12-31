# NeRF Model Architecture and Training Scaffold

This repository contains PyTorch implementations of a basic NeRF MLP and a DynamicNeRF-style deformation head. It is an early architecture and learning project, not a completed real-time reconstruction system.

## What is implemented

- Positional encoding for 3D positions, view directions and time.
- A static NeRF MLP that predicts RGB values and density from position and viewing direction.
- A DynamicNeRF wrapper that predicts a 3D deformation vector from position and time.
- A small Flask upload/session interface.
- Unit tests for model output shapes and ranges.

## What is not implemented yet

- The dataset loader for LLFF or Blender scenes. The current loader raises NotImplementedError rather than returning dummy random images.
- Camera-ray generation, ray sampling and volume rendering.
- The NeRF reconstruction loss and optimizer step. The trainer raises NotImplementedError until these parts are added.
- A rendering pipeline that applies the predicted deformation to scene samples.
- Quantization, hash-grid encoding, TensorRT export or Jetson deployment.
- Measured FPS, PSNR, memory or temporal-consistency results.

The Flask app accepts image uploads for a UI experiment, but it does not train a NeRF or generate a reconstruction.

## Install

Python 3.8+ and PyTorch are required. Create a virtual environment and install the package with its development dependencies:

    python -m venv .venv
    pip install -e ".[dev]"

## Run the model tests

    pytest tests/ -q

The tests check tensor shapes and output ranges. They do not demonstrate scene reconstruction quality.

## Training status

The training entry point is present as a scaffold, but it intentionally stops with NotImplementedError because ray sampling, volume rendering and the reconstruction loss are not implemented. Do not interpret a checkpoint or zero-loss log from an earlier version as a trained NeRF model.

## Next steps

1. Add a real LLFF or Blender dataset reader.
2. Implement camera-ray generation and stratified sampling.
3. Add volume rendering and a photometric reconstruction loss.
4. Train on a small static scene and record a reproducible PSNR result.
5. Add a separate dynamic-scene experiment before making edge-device claims.

This repository is a work in progress. No real-time or edge-GPU performance is claimed.
