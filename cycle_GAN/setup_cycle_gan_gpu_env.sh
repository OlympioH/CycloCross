#!/usr/bin/env bash
set -euo pipefail

# Creates a clean GPU-only Conda env for CycleGAN and registers a Jupyter kernel.
# Usage:
#   ./setup_cycle_gan_gpu_env.sh [env_name]

ENV_NAME="${1:-cycle_GAN_gpu}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
YAML_FILE="$SCRIPT_DIR/cycle_GAN_gpu_only.yml"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found in PATH. Activate Conda first." >&2
  exit 1
fi

echo "[1/4] Removing existing env (if present): $ENV_NAME"
conda env remove -n "$ENV_NAME" -y >/dev/null 2>&1 || true

echo "[2/4] Creating clean GPU env from $YAML_FILE"
conda env create -n "$ENV_NAME" -f "$YAML_FILE"

echo "[3/4] Registering Jupyter kernel: $ENV_NAME"
conda run -n "$ENV_NAME" python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python ($ENV_NAME)"

echo "[4/4] Verifying PyTorch CUDA"
conda run -n "$ENV_NAME" python - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda build:', torch.version.cuda)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
else:
    print('No GPU visible in this runtime. Ensure container/VM exposes GPU.')
PY

echo "Done. In VS Code, select kernel: Python ($ENV_NAME)."
