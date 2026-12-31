# Installation

This project currently provides PyTorch model classes and a small test suite. It does not yet provide a complete NeRF training or edge-device deployment pipeline.

## Requirements

- Python 3.8 or later.
- PyTorch compatible with your CPU or CUDA environment.
- Git and pip.

## Setup

Clone the repository and create a virtual environment:

    git clone https://github.com/rishav-raj-quant/Neural-Radiance-Field-NeRF-for-Dynamic-scence-Reconstruction.git
    cd Neural-Radiance-Field-NeRF-for-Dynamic-scence-Reconstruction

    python -m venv .venv
    pip install -e ".[dev]"

If you need a CUDA-enabled PyTorch build, install the version that matches your local CUDA driver using the official PyTorch installation selector before installing the remaining project dependencies.

## Run tests

    pytest tests/ -q

The tests cover the current model forward passes. They do not validate training, rendering or reconstruction quality.

## Training

The training command is not ready to run. Dataset loading, ray sampling, volume rendering and the reconstruction loss still need implementation. The current training and data-loading classes raise NotImplementedError to make this limitation explicit.

## Edge devices

Jetson, TensorRT and other edge-device deployment steps are not included because no edge inference pipeline or benchmark is currently available.
