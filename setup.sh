#!/usr/bin/env bash
# GRAPE code package — install + minimal run instructions.
#
#   bash setup.sh
#   source .venv/bin/activate
#
# Attacks (train classifiers once, then run):
#   python train_mnist.py
#   python train_cifar10.py
#   python exp_attack.py --dataset mnist --methods grape --n-images 10
#   python exp_attack.py --dataset cifar10 --methods grape gibo mpd turbo --n-images 10
#
# Prompt optimization (BOLT PO tasks; first run downloads HF tabular data):
#   python exp_prompt.py --quick
#   python exp_prompt.py --n-trials 10 --n-iterations 100
#
# Hyperparameters: see utils.py (OPTIMIZERS). Defaults match the paper supplement.
# Optional env: PYTHON_VERSION=3.10  TORCH_CUDA=cu124|cu121|cu128|cpu
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_CUDA="${TORCH_CUDA:-cu124}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "== checking system build deps (needed for Triton on GPU) =="
if command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PY_VERSION="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  PY_INCLUDE="$("$PYTHON_BIN" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
  MISSING_APT=()
  if [[ ! -f "${PY_INCLUDE}/Python.h" ]]; then
    MISSING_APT+=("python${PY_VERSION}-dev")
  fi
  if ! command -v gcc >/dev/null 2>&1; then
    MISSING_APT+=("build-essential")
  fi
  if ((${#MISSING_APT[@]} > 0)); then
    echo "warning: missing system packages that may be required for GPU kernels:"
    echo "  sudo apt install ${MISSING_APT[*]}"
  fi
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "== installing uv =="
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1091
  source "$HOME/.local/bin/env" 2>/dev/null || true
  export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv not found on PATH after install. Add ~/.local/bin to PATH and retry."
  exit 1
fi

echo "== checking for GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
  echo "warning: nvidia-smi not found; will fall back to CPU if TORCH_CUDA=cpu"
fi

echo "== creating venv (.venv, Python ${PYTHON_VERSION}) =="
uv venv --python "${PYTHON_VERSION}" .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo "== installing PyTorch (${TORCH_CUDA}) =="
if [[ "${TORCH_CUDA}" == "cpu" ]]; then
  uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
  uv pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
fi

echo "== installing remaining requirements (includes bolt-bench) =="
uv pip install -r requirements.txt

echo "== sanity check =="
python -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"
python -c "import bolt; print('bolt-bench OK')"
python -c "from grape import GRAPE; from baseline import MPD, GIBO; from utils import OPTIMIZERS, get_device; print('grape imports OK')"

echo
echo "Setup complete."
echo "  source .venv/bin/activate"
echo "  python train_mnist.py"
echo "  python exp_attack.py --dataset mnist --methods grape --n-images 1"
echo "  python exp_prompt.py --quick"
