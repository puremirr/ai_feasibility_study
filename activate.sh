#!/bin/bash
# STARK Physical AI Feasibility Study - Environment Activation
source /opt/homebrew/Caskroom/miniforge/base/etc/profile.d/conda.sh
conda activate stark
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTORCH_ENABLE_MPS_FALLBACK=1
echo "STARK env activated | Python $(python3 --version) | PyTorch MPS ready"
