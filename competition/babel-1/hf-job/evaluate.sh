#!/usr/bin/env bash
# Score Qwen3.6-35B-A3B base and BABEL-1 v5 on the frozen challenge_v1 packets, seeds 42/43/44.
# Runs on one H200 through Hugging Face Jobs under your own HF login; the bundle is public, so the
# job reads it without a token and keeps results in the job (--no-upload). About 70 minutes, ~$6.
# The stock PyTorch image is used because public.ecr.aws rate-limited HF's pulls of the Halo image;
# Halo 1.3.0 and the uv.lock pins are installed on top, so finalize_loaded_model is Halo's own.
set -euo pipefail

BUNDLE="${BUNDLE:-andorlabs/babel-1-v5-job}"
REVISION="${REVISION:-cbc7c96e74ee7b7b920ba43d2dd0ec13db75d1e3}"
SEEDS="${SEEDS:-42,43,44}"
IMAGE="pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime"
PINS="transformers==5.24.1 peft==0.22.0 accelerate==1.11.0 flash-linear-attention==0.6.0 safetensors==0.8.0 tokenizers==0.23.1 huggingface-hub==1.33.0"
HALO="https://github.com/whitecircle/halo/archive/refs/tags/v1.3.0.tar.gz"
PIP="pip install -q --no-cache-dir --break-system-packages --root-user-action=ignore"

read -r -d '' WORKER <<EOF || true
import runpy, sys
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id='$BUNDLE', repo_type='model', revision='$REVISION',
                      allow_patterns=['code/bench_contract.py', 'code/hf_benchmark_job.py'])
sys.path.insert(0, p + '/code')
sys.argv = ['hf_benchmark_job.py', '--bundle-repo', '$BUNDLE', '--bundle-revision', '$REVISION',
            '--output-dir', '/data/results', '--max-wall-seconds', '5400', '--roles', 'tuned,base',
            '--seeds', '$SEEDS', '--packet-set', 'challenge_v1', '--attention-backend', 'sdpa',
            '--batch-size', '1', '--no-upload']
runpy.run_path(p + '/code/hf_benchmark_job.py', run_name='__main__')
EOF

hf jobs run --flavor h200 --timeout 95m -e HF_HOME=/data/hf \
  -e BABEL_JOB_IMAGE="$IMAGE + halo v1.3.0 (no-deps) + uv.lock pins" "$IMAGE" \
  bash -c "$PIP $PINS && $PIP --no-deps $HALO && python -c \"$WORKER\""
