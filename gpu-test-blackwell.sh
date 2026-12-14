#!/usr/bin/env bash
# Standalone local diagnostic for glm-runpod v1.2.1, after its managed gpu-test.
# No Pod API, training dataset or model shards. This does not modify cuda.lock.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")"
root="$PWD"
original="$root/local-work"
export WORK="$original/blackwell-215"
export MODEL_DIR="$root/local-base"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH PYTHONOPTIMIZE PYTHONSTARTUP UV_PROJECT_ENVIRONMENT
unset UV_SYSTEM_PYTHON UV_TARGET UV_PREFIX UV_PYTHON UV_CONFIG_FILE UV_NO_MANAGED_PYTHON
unset RUNPOD_API_KEY STOP_AFTER_MIN DATA
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export UV_NO_CONFIG=1 UV_CACHE_DIR="$original/uv-cache" UV_HTTP_TIMEOUT=240
export UV_PYTHON_INSTALL_DIR="$original/python-cuda"
export UV_PYTHON_INSTALL_BIN=0 UV_PYTHON_DOWNLOADS=never
export XDG_CACHE_HOME="$WORK/cache" TRITON_CACHE_DIR="$WORK/triton"
export HF_HOME="$WORK/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export CUDA_CACHE_PATH="$WORK/cuda" TORCHINDUCTOR_CACHE_DIR="$WORK/torchinductor"
export PYTORCH_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
for f in checks.py glm.py prepare.py snapshot.json local-base/tokenizer.json; do
    [[ -f "$f" ]] || { echo "Missing $f. Put the script next to run.sh after gpu-test 1.2.1."; exit 2; }
done
[[ ! -L "$WORK" ]] || { echo "Refusing symlink: $WORK"; exit 2; }
mkdir -p "$WORK/logs"
exec 9>"$original/launcher.lock"
flock -n 9 || { echo "Another test holds the workspace lock"; exit 2; }
exec > >(tee "$WORK/logs/test-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
uvbin="$original/bootstrap/bin/uv"
if [[ ! -x "$uvbin" ]]; then uvbin=$(command -v uv || true); fi
[[ -x "$uvbin" ]] || { echo "uv missing. Run the original managed gpu-test first."; exit 2; }
venv="$WORK/venv"
[[ ! -L "$venv" ]] || { echo "Refusing symlink: $venv"; exit 2; }
if [[ ! -x "$venv/bin/python" ]]; then
    [[ ! -e "$venv" ]] || { echo "Incomplete venv at $venv"; exit 2; }
    "$uvbin" venv --managed-python --python 3.12 "$venv"
fi
py="$venv/bin/python"
"$py" -I - "$venv" "$UV_PYTHON_INSTALL_DIR" <<'PY'
import sys, sysconfig
from pathlib import Path
base = Path(sys.base_prefix).resolve()
header = Path(sysconfig.get_path("include"), "Python.h").resolve()
if (sys.version_info[:2] != (3,12) or sys.prefix == sys.base_prefix
        or Path(sys.prefix).resolve() != Path(sys.argv[1]).resolve()
        or not base.is_relative_to(Path(sys.argv[2]).resolve())
        or not header.is_relative_to(base) or not header.is_file()):
    sys.exit("Expected a private project Python 3.12 with Python.h")
print("Test venv:", sys.prefix, "| headers:", header)
PY
cat > "$WORK/requirements.tmp" <<'LOCK'
accelerate==1.16.0
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
bitsandbytes==0.51.0
click==8.5.1
cuda-bindings==13.5.1
cuda-pathfinder==1.9.1
cuda-toolkit==13.2.2
einops==0.8.1
filelock==4.5.3
fla-core==0.6.1
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.1
httpx2==2.18.1
huggingface-hub==2.7.0
idna==3.22
jinja2==3.1.6
kernels==0.19.1
markdown-it-py==4.3.0
markupsafe==3.0.4
mdurl==0.1.2
mpmath==1.3.0
networkx==3.7
numpy==2.5.5
nvidia-cublas==13.4.1.3
nvidia-cuda-cccl==13.3.5.0.6
nvidia-cuda-cupti==13.2.86
nvidia-cuda-nvrtc==13.2.86
nvidia-cuda-runtime==13.2.86
nvidia-cudnn-cu13==9.26.0.51
nvidia-cufft==12.2.0.57
nvidia-cufile==1.17.1.22
nvidia-cusolver==12.2.0.11
nvidia-cusparse==12.7.10.12
nvidia-cusparselt-cu13==0.8.1
nvidia-nccl-cu13==2.30.7
nvidia-nvjitlink==13.5.79
nvidia-nvshmem-cu13==3.7.2
nvidia-nvtx==13.2.86
packaging==26.4
peft==0.22.0
psutil==7.2.2
pydantic==2.14.4
pydantic-core==2.50.5
pygments==2.21.0
pyyaml==6.0.4
regex==2026.12.10
rich==15.0.0
safetensors==0.8.0
setuptools==84.2.1
shellingham==1.5.4
socksio==1.0.0
sympy==1.14.0
tokenizers==0.23.3
tomlkit==0.15.3
torch==2.15.0
tqdm==4.70.1
transformers==5.27.1
triton==3.9.0
truststore==0.10.5
typer==0.29.3
typing-extensions==4.16.0
typing-inspection==0.4.5
LOCK
mv "$WORK/requirements.tmp" "$WORK/requirements.lock"
# Only pinned binary wheels. Reuse cached downloads, copy files into a private venv.
"$uvbin" pip sync --no-config --python "$py" --link-mode copy --only-binary :all: \
    --default-index https://pypi.org/simple "$WORK/requirements.lock"
"$uvbin" pip check --python "$py"
export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
"$py" -I -u - "$root" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import torch
import triton
print("torch", torch.__version__, "CUDA", torch.version.cuda, "Triton", triton.__version__)
if (torch.__version__.split("+")[0], torch.version.cuda, triton.__version__) != ("2.15.0","13.2","3.9.0"):
    sys.exit("Unexpected wheel combination")
if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
    sys.exit("Select one visible CUDA device")
from triton.runtime import driver
print("Triton driver:", torch.cuda.get_device_name(0), driver.active.get_current_target())
from checks import check, masks, tiny, fake
from prepare import fetch
from glm import loss, adapt, place, glm
torch.set_num_threads(2)
fetch(weights=False)
masks()
grouped = check("cuda")
torch.cuda.synchronize()
print("Baseline OK. Synthetic long-sequence tests, tiny model, no real dataset.")
def stress(device, lengths, grouped):
    torch.manual_seed(3407)
    m = tiny()
    bank = fake(m)
    model = adapt(place(m, bank.__getitem__, device, grouped), rank=4, alpha=8)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, foreach=False, weight_decay=0)
    kda = glm.chunk_kimi_delta_attention
    observed = []

    def tracked(q, *args, **kwargs):
        observed.append(int(q.shape[1]))
        return kda(q, *args, **kwargs)

    glm.chunk_kimi_delta_attention = tracked
    try:
        for n in lengths:
            print(f"Testing T={n} ...", flush=True)
            observed.clear()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ids = [1] + torch.randint(3, 256, (n-2,)).tolist() + [2]
            prefix = max(2, n//10)
            labels = [-100]*prefix + ids[prefix:]
            optimizer.zero_grad(set_to_none=True)
            value = loss(model, (ids, labels), device, n-prefix)
            if not torch.isfinite(value):
                raise RuntimeError(f"non-finite loss at T={n}")
            value.backward()
            if n not in observed:
                raise RuntimeError(f"KDA did not receive T={n}: {observed}")
            if any(p.grad is None for p in params):
                raise RuntimeError(f"missing LoRA gradient at T={n}")
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if not norm.item() > 0:
                raise RuntimeError(f"zero gradient at T={n}")
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in params):
                raise RuntimeError(f"non-finite adapter at T={n}")
            extra = ""
            if device == "cuda":
                torch.cuda.synchronize()
                extra = f" peak_allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB"
            print(f"PASS T={n} loss={value.item():.5f} grad={norm.item():.5f}{extra}")
    finally:
        glm.chunk_kimi_delta_attention = kda

stress("cuda", (257, 2048, 8208), grouped)
print("Blackwell extended test OK | grouped_mm =", grouped)
PY
