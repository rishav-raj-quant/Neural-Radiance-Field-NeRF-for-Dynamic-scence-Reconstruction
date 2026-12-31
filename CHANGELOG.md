# Changelog

## Unreleased

### Added
- Shape tests for the static NeRF and DynamicNeRF-style model classes.
- Clear project notes describing the current training and data-loading limitations.

### Changed
- The upload application now reports that training is not implemented instead of showing a simulated completed run.
- The data loader and trainer now raise explicit NotImplementedError messages rather than returning dummy data or zero-loss results.
- Previous unverified FPS, PSNR and GPU-memory figures have been removed from the results summary.

## 0.1.0 - 2025-10-09

Initial repository scaffold, including model classes, a training interface, an upload/session prototype and project documentation.
