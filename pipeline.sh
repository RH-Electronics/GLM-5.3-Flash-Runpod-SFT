#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
# v1.2.1: the CUDA runtime has its own CPython, headers and venv.
mode=$1
shift
export HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HOME="${HF_HOME:-$WORK/hf}"
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=30
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORK/uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$WORK/python}"
export UV_HTTP_TIMEOUT=240 UV_LINK_MODE=copy
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORK/triton}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
[[ $(uname -ms) == 'Linux x86_64' ]] || { echo 'Use x86_64 Linux'; exit 2; }
case "$mode" in
  smoke|train|gpu-test)
    nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    [[ ${driver%%.*} -ge 580 ]] || { echo 'Choose CUDA 13 compatible host driver (580+)'; exit 2; }
    ;;
esac
if [[ "$mode" != test && "$mode" != gpu-test ]]; then
  data="${DATA:-/workspace/dataset.jsonl}"
  args=("$@")
  for ((i=0; i<${#args[@]}; ++i)); do
    case "${args[i]}" in
      --data) data="${args[i+1]}";;
      --data=*) data="${args[i]#--data=}";;
    esac
  done
  [[ -s "$data" ]] || { echo "Missing or empty dataset: $data"; exit 2; }
  set -- --data "$data" "$@"
fi
# Bootstrap only into WORK and never change the system or a user's bin directory.
uvbin=$(command -v uv || true)
if [[ -z "$uvbin" ]] || ! "$uvbin" venv --help 2>/dev/null | grep -F -- '--managed-python' >/dev/null; then
  uvbin="$WORK/bootstrap/bin/uv"
  if [[ ! -x "$uvbin" ]]; then
    python3 -m pip --isolated install --no-cache-dir --disable-pip-version-check --target "$WORK/bootstrap" --only-binary=:all: uv==0.13.13
  fi
fi

check_cuda_build() {
  "$py" -I - "$v" "$UV_PYTHON_INSTALL_DIR" "$mode" <<'PY'
import os, shutil, subprocess, sys, sysconfig, tempfile
from pathlib import Path

venv, managed = (Path(x).resolve() for x in sys.argv[1:3])
base = Path(sys.base_prefix).resolve()
header = (Path(sysconfig.get_path("include")) / "Python.h").resolve()
if (sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython"
        or Path(sys.prefix).resolve() != venv or sys.prefix == sys.base_prefix
        or not base.is_relative_to(managed) or not header.is_relative_to(base)):
    sys.exit("Expected project-managed CPython 3.12. Check " + str(venv))
if not header.is_file():
    sys.exit(f"Missing managed header: {header}. No system packages were changed.")
print("Managed CPython", sys.version.split()[0], "|", header)
if sys.argv[3] == "stage":
    sys.exit(0)  # The staging machine may have no compiler or GPU.
cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
if not cc or not shutil.which(cc):
    sys.exit("A working host C compiler (gcc or clang) is needed for Triton.")
with tempfile.TemporaryDirectory(dir=os.environ["WORK"]) as tmp:
    subprocess.run([cc, "-I" + str(header.parent), "-fPIC", "-shared", "-x", "c",
                    "-", "-o", str(Path(tmp)/"check.so")],
                   input=b"#include <Python.h>\nint probe(void){return PY_VERSION_HEX;}\n",
                   check=True)
print("C compiler + Python.h OK:", cc)
PY
}

check_triton_driver() {
  "$py" -I - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Select a single CUDA GPU with CUDA_VISIBLE_DEVICES")
from triton.runtime import driver
target = driver.active.get_current_target()
if target.backend != "cuda":
    raise SystemExit(f"Expected CUDA, got {target}")
print("Triton CUDA driver OK:", torch.cuda.get_device_name(0), target)
PY
}

setup_env() {
  local profile="$1" lock="$root/$1.lock"
  local v="$WORK/venv-$profile"
  local options=()
  case "$profile" in
    cuda)
      v="$WORK/venv-cuda-managed"
      options+=(--extra-index-url https://download.pytorch.org/whl/cu130)
      unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_SYSTEM_PYTHON UV_PYTHON UV_PROJECT_ENVIRONMENT
      unset UV_NO_MANAGED_PYTHON UV_TARGET UV_PREFIX UV_CONFIG_FILE UV_PYTHON_PREFERENCE
      export UV_PYTHON_INSTALL_DIR="$WORK/python-cuda" UV_PYTHON_BIN_DIR="$WORK/python-cuda-bin"
      export UV_PYTHON_INSTALL_BIN=0 UV_CACHE_DIR="$WORK/uv-cache" UV_NO_CONFIG=1
      export TRITON_CACHE_DIR="$WORK/triton-managed" CUDA_CACHE_PATH="$WORK/cuda-cache"
      export TORCHINDUCTOR_CACHE_DIR="$WORK/torchinductor" XDG_CACHE_HOME="$WORK/cache"
      export PYTHONNOUSERSITE=1
      if [[ -L "$v" || -L "$UV_PYTHON_INSTALL_DIR" ]]; then
        echo "Expected real directories for the managed CUDA environment." >&2
        exit 2
      fi
      if [[ ! -x "$v/bin/python" ]]; then
        if [[ -e "$v" ]]; then
          echo "Incomplete environment: $v. Move it aside and retry." >&2
          exit 2
        fi
        "$uvbin" venv --managed-python --python 3.12 "$v"
      fi
      py="$v/bin/python"
      check_cuda_build
      export VIRTUAL_ENV="$v" PATH="$v/bin:$PATH"
      ;;
    cpu) options+=(--extra-index-url https://download.pytorch.org/whl/cpu);;
  esac
  if [[ "$profile" != cuda && ! -x "$v/bin/python" ]]; then
    if [[ -d "$v" ]]; then mv "$v" "$v.broken.$(date +%s)"; fi
    "$uvbin" venv --python 3.12 "$v"
  fi
  py="$v/bin/python"
  if ! cmp -s "$lock" "$v/installed.lock"; then
    "$uvbin" pip sync --python "$py" --only-binary :all: --index-strategy unsafe-best-match "${options[@]}" "$lock"
    "$uvbin" pip check --python "$py"
    cp "$lock" "$v/installed.lock"
  fi
  "$py" -c 'import sys; assert sys.version_info[:2]==(3,12); print(sys.executable,sys.version.split()[0])'
}
case "$mode" in
  audit|prefetch|verify) setup_env audit; exec "$py" "$root/prepare.py" "$mode" "$@";;
  stage) setup_env audit; "$py" "$root/prepare.py" audit "$@"
         setup_env cuda
         PYTHONPATH="$root" exec "$py" -c 'from prepare import fetch; fetch(True)' ;;
  test)
    setup_env cpu
    echo "OFFLINE TEST with simulated RunPod responses"
    "$py" "$root/test_guard.py"
    "$py" "$root/checks.py" cpu
    if [[ -f "$root/test_literals.py" ]]; then "$py" "$root/test_literals.py"; fi
    exec "$py" "$root/test_resume.py";;
  gpu-test) setup_env cuda; check_triton_driver; exec "$py" "$root/checks.py" cuda;;
  smoke|train) setup_env cuda; check_triton_driver; exec "$py" "$root/train.py" "$mode" "$@";;
esac
