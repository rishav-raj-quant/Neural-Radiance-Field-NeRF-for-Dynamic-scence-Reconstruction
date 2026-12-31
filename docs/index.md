# NeRF Project Notes

This page describes the files currently present in the repository.

## Start here

- README.md — current scope and limitations.
- INSTALL.md — supported development setup.
- EXPERIMENTS_RESULTS.md — why earlier performance figures are not reported.

## Source code

- src/models/nerf.py — positional encoding, static NeRF MLP and DynamicNeRF-style deformation head.
- src/data_loader.py — dataset-loader interface; LLFF/Blender loading is not implemented.
- src/train.py — trainer scaffold; ray sampling and volume rendering are not implemented.
- applications/01_3D_Reconstruction_App.py — image-upload/session interface; it does not run model training.

## Tests

- tests/test_nerf_model.py — checks output shapes and ranges for the current model classes.
- tests/run_tests.sh — runs the current pytest suite.

## Project status

The model architecture is an experiment. Dataset loading, rendering, training and edge-device deployment remain future work. No FPS, PSNR or memory benchmark is currently verified.
