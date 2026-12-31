#!/usr/bin/env bash
set -euo pipefail

python -m pytest tests/test_nerf_model.py -q
