#!/usr/bin/env bash
# Terminal 1: the openpi torch pi0.5 policy server on localhost:8000 (loads ~7GB, ready in ~30s).
# Keep this running while you use the UI or run_instruction.
source "$(cd "$(dirname "$(readlink -f "$0")")" && pwd)/env.sh"
exec env JAX_PLATFORMS=cpu python "$PROJ/repos/openpi/scripts/serve_policy.py" --port 8000 policy:checkpoint \
  --policy.config=pi05_droid_jointpos_polaris \
  --policy.dir="$HOME/.cache/openpi/pi05_droid_jointpos_polaris_pytorch"
