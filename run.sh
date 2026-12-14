#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
export WORK="${WORK:-/workspace/glm-work}"
export MODEL_DIR="${MODEL_DIR:-/workspace/glm-base}"
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
unset PYTHONPATH
case "${1:-}" in
  audit|prefetch|verify|test|gpu-test|smoke|train|stage) ;;
  *) echo 'Usage: bash run.sh {audit|prefetch|verify|stage|test|gpu-test|smoke|train} [--data /workspace/dataset.jsonl] [options]'
     echo 'Set STOP_AFTER_MIN and RUNPOD_API_KEY for RunPod server deadline + stop at exit. See README.md.'; exit 2;;
esac
mkdir -p "$WORK/logs"
# One launcher per workspace. A rejected concurrent job must not stop a live job.
exec 9>"$WORK/launcher.lock"
flock -n 9 || { echo 'Another launcher holds WORK/launcher.lock'; exit 2; }
exec > >(tee -a "$WORK/logs/$1-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
exec python3 "$root/guard.py" "$@"
