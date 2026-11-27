#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv}"
TORCH_VERSION="${TORCH_VERSION:-2.7.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
BUILD_NATIVE_POTENTIALS="${BUILD_NATIVE_POTENTIALS:-1}"

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
PYTHON="${VENV_DIR}/bin/python"
"${PYTHON}" -m pip install --upgrade pip setuptools wheel
"${PYTHON}" -m pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"
"${PYTHON}" -m pip install -r "${PROJECT_DIR}/requirements.txt"

if [[ "${BUILD_NATIVE_POTENTIALS}" == "1" ]]; then
  ARCHIVE="${PROJECT_DIR}/functions/gsl-latest.tar.gz"
  SOURCE_NAME="${GSL_SOURCE_NAME:-gsl-2.7.1}"
  tar -xzf "${ARCHIVE}" -C "${PROJECT_DIR}/functions"
  pushd "${PROJECT_DIR}/functions/${SOURCE_NAME}" >/dev/null
  ./configure --prefix="${PROJECT_DIR}/functions/gsl"
  make -j"${BUILD_JOBS:-$(nproc)}"
  make install
  popd >/dev/null
  pushd "${PROJECT_DIR}/functions" >/dev/null
  "${PYTHON}" setup.py build_ext --inplace
  popd >/dev/null
fi

export LD_LIBRARY_PATH="${PROJECT_DIR}/functions/gsl/lib:${LD_LIBRARY_PATH:-}"
"${PYTHON}" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'devices', torch.cuda.device_count())"
if [[ "${BUILD_NATIVE_POTENTIALS}" == "1" ]]; then
  pushd "${PROJECT_DIR}" >/dev/null
  POTNET_BESSEL_BACKEND=native "${PYTHON}" -c "import algorithm; print('potential backend', algorithm.BESSEL_BACKEND)"
  popd >/dev/null
fi
PYTHONDONTWRITEBYTECODE=1 "${PYTHON}" -B -m unittest discover -s "${PROJECT_DIR}/tests" -v
