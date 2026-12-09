#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

VENV_DIR="${VENV_DIR:-${PROJECT_ROOT}/.venv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_VERSION="${TORCH_VERSION:-2.5.1}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.5.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.1}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECT_ROOT}/.cache/uv}"
UV_INSTALL_DIR="${UV_INSTALL_DIR:-${PROJECT_ROOT}/.local}"
UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${PROJECT_ROOT}/.local/share/uv/python}"

echo "[setup] project=${PROJECT_ROOT}"
echo "[setup] venv=${VENV_DIR}"
echo "[setup] python=${PYTHON_VERSION}"
echo "[setup] torch=${TORCH_VERSION}"
echo "[setup] torch_index=${TORCH_INDEX_URL}"

if command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
elif [[ -x "${UV_INSTALL_DIR}/uv" ]]; then
  UV_BIN="${UV_INSTALL_DIR}/uv"
elif [[ -x "${UV_INSTALL_DIR}/bin/uv" ]]; then
  UV_BIN="${UV_INSTALL_DIR}/bin/uv"
else
  if ! command -v curl >/dev/null 2>&1; then
    echo "[error] uv is unavailable and curl is required to install it" >&2
    exit 1
  fi
  echo "[setup] installing uv into ${UV_INSTALL_DIR}"
  curl -LsSf https://astral.sh/uv/install.sh |
    env UV_INSTALL_DIR="${UV_INSTALL_DIR}" UV_NO_MODIFY_PATH=1 sh
  if [[ -x "${UV_INSTALL_DIR}/uv" ]]; then
    UV_BIN="${UV_INSTALL_DIR}/uv"
  elif [[ -x "${UV_INSTALL_DIR}/bin/uv" ]]; then
    UV_BIN="${UV_INSTALL_DIR}/bin/uv"
  else
    echo "[error] uv installer completed but no uv binary was found" >&2
    exit 1
  fi
fi

mkdir -p "${UV_CACHE_DIR}" "${UV_PYTHON_INSTALL_DIR}"
export UV_CACHE_DIR UV_PYTHON_INSTALL_DIR

echo "[setup] uv=${UV_BIN}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  "${UV_BIN}" venv --python "${PYTHON_VERSION}" --seed "${VENV_DIR}"
fi
PYTHON_BIN="${VENV_DIR}/bin/python"
"${UV_BIN}" pip install --python "${PYTHON_BIN}" \
  --index-url "${TORCH_INDEX_URL}" \
  "torch==${TORCH_VERSION}" \
  "torchaudio==${TORCHAUDIO_VERSION}" \
  "torchvision==${TORCHVISION_VERSION}"
"${UV_BIN}" pip install --python "${PYTHON_BIN}" -r "${PROJECT_ROOT}/requirements.txt"
"${UV_BIN}" pip install --python "${PYTHON_BIN}" --no-deps -e "${PROJECT_ROOT}"

"${PYTHON_BIN}" - <<'PY'
import torch

print(f"[verify] torch={torch.__version__}")
print(f"[verify] cuda_available={torch.cuda.is_available()}")
print(f"[verify] cuda_version={torch.version.cuda}")
if torch.cuda.is_available():
    print(f"[verify] gpu={torch.cuda.get_device_name(0)}")
PY

echo "[done] activate with: source ${VENV_DIR}/bin/activate"
