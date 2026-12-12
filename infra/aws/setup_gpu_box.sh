#!/usr/bin/env bash
set -euo pipefail

# Bootstrap uv + Python 3.12 + GPU/training dependencies on an AWS DLAMI EC2 box.
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "[1/3] Checking GPU visibility..."
nvidia-smi

echo "[2/3] Installing Python 3.12 environment with [gpu,train,eval-vision]..."
uv sync --python 3.12 --extra dev --extra gpu --extra train --extra eval-vision

echo "[3/3] Verifying PyTorch CUDA availability..."
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print('CUDA OK:', torch.cuda.get_device_name(0))"

if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "Verifying gated black-forest-labs/FLUX.1-dev access..."
  uv run python -c "import os, urllib.request; req=urllib.request.Request('https://huggingface.co/api/models/black-forest-labs/FLUX.1-dev', headers={'Authorization':'Bearer '+os.environ['HF_TOKEN']}); print('HF status:', urllib.request.urlopen(req).status)"
fi
