#!/usr/bin/env bash
# Project environment bootstrap. `source` this before any vf0s work.
# Activates the standard `vf0s` conda env (~/miniconda3/envs/vf0s). Caches use their
# normal home defaults (~/.cache/{pip,huggingface,openpi}).
# PROJ = parent of hri_interface/ (this file lives at <proj>/hri_interface/env.sh).
export PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NO_GCE_CHECK=true            # skip GCE metadata probe (non-GCE box)
export OMNI_KIT_ACCEPT_EULA=YES     # accept Isaac Sim/Omniverse EULA non-interactively
export TORCH_COMPILE_DISABLE=1      # pi05 sets max-autotune; run eager (avoids slow compile + triton mismatch)
source /home/stargazer/miniconda3/etc/profile.d/conda.sh
conda activate vf0s
