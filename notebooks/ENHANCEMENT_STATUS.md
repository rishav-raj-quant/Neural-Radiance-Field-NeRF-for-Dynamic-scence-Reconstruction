# NeRF Project Status

The repository currently contains a basic static NeRF MLP, a DynamicNeRF-style deformation head, a small Flask upload/session interface and model-shape tests.

## Implemented

- Positional encoding for positions, directions and time.
- RGB and density output heads in the static NeRF MLP.
- A temporal deformation head that predicts a 3D displacement vector.
- Basic tests for model output shapes and ranges.

## Not implemented

- LLFF/Blender data loading.
- Camera-ray generation, sampling and volume rendering.
- Reconstruction loss and optimizer steps.
- Applying predicted deformation during rendering.
- Real-time rendering, quantization or edge-GPU deployment.

The training and data-loading entry points now stop with explicit NotImplementedError messages instead of returning dummy data or zero-loss results.

## Next milestone

Implement a dataset reader and a minimal static-scene volume-rendering loop. Train on one small scene and record the dataset, hardware, settings and evaluation metrics before adding performance claims.
