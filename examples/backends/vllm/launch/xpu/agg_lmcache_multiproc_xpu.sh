#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -e

# Explicitly set PROMETHEUS_MULTIPROC_DIR (K8s-style deployment)
# Use unique directory per test run to avoid conflicts
export PROMETHEUS_MULTIPROC_DIR=${PROMETHEUS_MULTIPROC_DIR:-/tmp/prometheus_multiproc_$$_$RANDOM}
rm -rf "$PROMETHEUS_MULTIPROC_DIR"
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"

# Device affinity: Use auto-selected device via ZE_AFFINITY_MASK if set by test framework,
# otherwise default to device 0
ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
export ZE_AFFINITY_MASK

# Cleanup function to remove the directory on exit
cleanup() {
    echo "Cleaning up..."
    rm -rf "$PROMETHEUS_MULTIPROC_DIR"
    kill 0
}
trap cleanup EXIT

SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
source "$SCRIPT_DIR/../../../../common/gpu_utils.sh"
source "$SCRIPT_DIR/../../../../common/launch_utils.sh"

export VLLM_TARGET_DEVICE=xpu

MODEL="Qwen/Qwen3-0.6B"

# ---- Tunable (override via env vars) ----
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_CONCURRENT_SEQS="${MAX_CONCURRENT_SEQS:-2}"

# Non-profiled XPU fallback: cap at 0.75 to leave headroom for the Level Zero
# driver/runtime, whose allocations vLLM's accounting doesn't track. The profiler
# path supplies its own --gpu-memory-utilization 0.01 via $GPU_MEM_ARGS.
GPU_MEM_ARGS=$(build_vllm_gpu_mem_args)

HTTP_PORT="${DYN_HTTP_PORT:-8000}"

# LMCache connector, chosen by the installed vLLM version:
#   legacy: vLLM < 0.35, the in-process LMCacheConnectorV1.
#   mp:     vLLM >= 0.35, where LMCacheConnectorV1 no longer loads with any
#           LMCache release. LMCacheMPConnector talks to an out-of-process
#           `lmcache server` and needs LMCache >= 0.5.8.
# Set LMCACHE_CONNECTOR=legacy or mp to override the choice.
if [[ -z "${LMCACHE_CONNECTOR:-}" ]]; then
    LMCACHE_CONNECTOR=$(python - <<'EOF'
import re
from importlib.metadata import version
major, minor = map(int, re.match(r"(\d+)\.(\d+)", version("vllm")).groups())
print("mp" if (major, minor) >= (0, 35) else "legacy")
EOF
)
fi

if [[ "$LMCACHE_CONNECTOR" == "mp" ]]; then
    LMCACHE_PORT="${LMCACHE_PORT:-5555}"
    LMCACHE_HTTP_PORT="${LMCACHE_HTTP_PORT:-8080}"

    print_launch_banner "Launching Aggregated + LMCache MP + Multiproc (1 GPU)" "$MODEL" "$HTTP_PORT"

    # --supported-transfer-mode auto: the XPU worker registers its KV cache
    # engine-driven (PREPARE/COMMIT); the default lmcache_driven mode needs CUDA
    # IPC or CPU SHM and rejects register_kv_cache_engine_driven_context.
    lmcache server \
      --l1-size-gb "${LMCACHE_L1_SIZE_GB:-8}" --eviction-policy LRU \
      --supported-transfer-mode auto \
      --port "$LMCACHE_PORT" --http-port "$LMCACHE_HTTP_PORT" &

    # Wait until the server's HTTP admin endpoint is healthy before launching workers.
    for _ in $(seq 1 60); do
      curl -sf "http://localhost:$LMCACHE_HTTP_PORT/healthcheck" >/dev/null 2>&1 && break
      sleep 1
    done
    curl -sf "http://localhost:$LMCACHE_HTTP_PORT/healthcheck" >/dev/null 2>&1 || {
      echo "lmcache server failed to become healthy on :$LMCACHE_HTTP_PORT" >&2
      exit 1
    }

    # LMCacheMPConnector rejects --kv-cache-memory-bytes on vLLM 0.35+, so the
    # profiler's $GPU_MEM_ARGS is not used; cap via --gpu-memory-utilization.
    # lmcache.mp.use_vmm_api false: with it on, the connector imports the KV cache
    # through POSIX file descriptors, which needs vLLM's enable_extensible_kv_cache,
    # supported only on CUDA and ROCm.
    MEM_ARGS="--gpu-memory-utilization ${GPU_MEMORY_UTILIZATION:-0.2} --disable-hybrid-kv-cache-manager"
    KV_TRANSFER_CONFIG="{\"kv_connector\":\"LMCacheMPConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.port\":$LMCACHE_PORT,\"lmcache.mp.use_vmm_api\":false}}"
else
    print_launch_banner "Launching Aggregated + LMCache + Multiproc (1 GPU)" "$MODEL" "$HTTP_PORT"

    MEM_ARGS="${GPU_MEM_ARGS:---gpu-memory-utilization 0.75}"
    KV_TRANSFER_CONFIG='{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both","kv_buffer_device":"xpu"}'
fi
echo "LMCache connector mode: $LMCACHE_CONNECTOR"

python -m dynamo.frontend &

# shellcheck disable=SC2086  # MEM_ARGS holds several flags
DYN_SYSTEM_PORT=${DYN_SYSTEM_PORT:-8081} \
  PROMETHEUS_MULTIPROC_DIR="$PROMETHEUS_MULTIPROC_DIR" \
  python -m dynamo.vllm --model "$MODEL" --enforce-eager \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_CONCURRENT_SEQS" \
  $MEM_ARGS \
  --kv-transfer-config "$KV_TRANSFER_CONFIG" &

# Exit on first worker failure; kill 0 in the EXIT trap tears down the rest
wait_any_exit
