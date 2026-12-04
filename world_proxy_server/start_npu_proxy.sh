#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PROXY_PYTHON_BIN:-/data/zyd_workspace/omni-env/bin/python}"
PORT="${PROXY_PORT:-8099}"
HOST="${PROXY_HOST:-0.0.0.0}"

if [ -f "/data/zyd_workspace/.metto_ds.env" ]; then
  # shellcheck disable=SC1091
  source "/data/zyd_workspace/.metto_ds.env"
fi
if [ -f "/data/zyd_workspace/.metto_glm.env" ]; then
  # shellcheck disable=SC1091
  source "/data/zyd_workspace/.metto_glm.env"
fi

export METTO_BASE_URL="${METTO_BASE_URL:-https://metto-api.com}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# L1 Incremental World Proxy NPU Allocation:
#   DeepSeek-V4.1-Flash / GLM-5.3-Flash -> L1 Scene Plan, Composition & Layout Editing
#   npu:1 -> Depth-Anything-V2-Metric (metric scale anchor)
#   npu:2 -> EdenLive-5B-Diffusers (on-demand video neural renderer)
#   npu:3 -> Resident Perception Stack: Pi3X (5.1GB) + SAM 3 (6.5GB)
#   CPU   -> 3D Box Detector (OWLv2 + BoxerNet 3D OBB proposals & multi-view fusion)
export PROXY_GEO_DEVICE="${PROXY_GEO_DEVICE:-${PROXY_MUNDO_DEVICE:-npu:3}}"
export PROXY_PIPELINE_PRESET="${PROXY_PIPELINE_PRESET:-l1_p1}"
export PROXY_PI3_SOURCE="${PROXY_PI3_SOURCE:-/data/zyd_workspace/third_party/Pi3}"
export PROXY_PI3X_CKPT="${PROXY_PI3X_CKPT:-/data/zyd_workspace/models/Pi3X/model.safetensors}"
export PROXY_SAM3_CKPT="${PROXY_SAM3_CKPT:-/data/zyd_workspace/models/sam3}"
export PROXY_BOXER_SOURCE="${PROXY_BOXER_SOURCE:-/data/zyd_workspace/third_party/boxer}"
export PROXY_BOXER_CKPT="${PROXY_BOXER_CKPT:-/data/zyd_workspace/models/boxer/boxernet_hw960in2x6d768-c88128f8.ckpt}"
export PROXY_NPU_DEVICE="${PROXY_NPU_DEVICE:-npu:1}"
export PROXY_DEPTH_MODEL="${PROXY_DEPTH_MODEL:-/data/zyd_workspace/models/Depth-Anything-V2-Metric-Indoor-Base-hf}"

cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" -m uvicorn world_proxy.server:app --host "$HOST" --port "$PORT"
