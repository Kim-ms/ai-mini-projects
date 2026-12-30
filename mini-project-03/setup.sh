#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export USE_HUB_KERNELS=0
export PYTHONPATH="$PWD/code/_shared${PYTHONPATH:+:$PYTHONPATH}"
export MP03_MODE=practice
for opt in "$@"; do
  if [[ "$opt" == "--completion" ]]; then export MP03_MODE=completion; fi
done
mkdir -p results
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTHONNOUSERSITE=1
export PIP_DISABLE_PIP_VERSION_CHECK=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DOWNLOAD_TIMEOUT=180 HF_HUB_ETAG_TIMEOUT=30
if [[ -z "${HF_HOME:-}" && -z "${HF_HUB_CACHE:-}" ]]; then
  export HF_HOME="$PWD/.work/hf"
fi
py="$(command -v python || command -v python3 || true)"
if [[ -z "$py" ]]; then
  echo 'Python 3이 설치된 GPU VM에서 실행하세요.'
  exit 1
fi
"$py" -u code/_shared/prepare.py "$@" 2>&1 | tee -a results/setup.log
