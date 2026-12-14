#!/usr/bin/env bash
# GLM-5.3-Flash Atlas A3 16-die 长上下文综合吞吐推荐配置一键拉起脚本（常驻服务）
# 默认配置：DP4 TP4 + EP16 + max_num_batched_tokens=16384 + P0-1/3/4 MRv2 调度优化（无 EPLB、无 SK）
#
# 外部机器使用前请按实际环境设置必需变量（未设置时不会硬编码依赖特定机房路径）：
#   MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8 \
#   VENV_PATH=/path/to/venv \
#   PROLOG_VENDOR=... KPOOL_VENDOR=... RKDA_VENDOR=... MEGAMOE_SHIM_DIR=... \
#   bash glm53_flash_opt_backup/code_and_ops/scripts/serve_16die_dp4_tp4_p0.sh
#
# 若未直接安装 perf/glm53-p0-mrv2-sched-opt 分支而是通过外挂目录覆盖，可设 VLLM_ASCEND_P0_DIR=/path/to/vllm_ascend_p0。
# 若需纯无损权重模式（关闭所有在线权重量化，仅保留 INT8 KV Cache），可设置：
#   GLM5_MOE_W4A8=0 GLM5_KDA_LINEAR_OPT=none GLM5_LMHEAD_W8A8=none
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKUP_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-9200}"
SERVED_NAME="${SERVED_NAME:-glm53-mk34}"

if [ -z "$MODEL_PATH" ]; then
  echo "ERROR: MODEL_PATH is required. Example: MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8 bash $0" >&2
  exit 2
fi
if [ ! -d "$MODEL_PATH" ]; then
  echo "ERROR: MODEL_PATH directory does not exist: $MODEL_PATH" >&2
  exit 2
fi

ASCEND_TOOLKIT_ENV="${ASCEND_TOOLKIT_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
ATB_ENV="${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}"
VENV_PATH="${VENV_PATH:-}"

set +u
if [ -n "$ASCEND_TOOLKIT_ENV" ] && [ -f "$ASCEND_TOOLKIT_ENV" ]; then
  # shellcheck disable=SC1090
  source "$ASCEND_TOOLKIT_ENV"
fi
if [ -n "$ATB_ENV" ] && [ -f "$ATB_ENV" ]; then
  # shellcheck disable=SC1090
  source "$ATB_ENV" >/dev/null 2>&1 || true
fi
if [ -n "$VENV_PATH" ]; then
  if [ ! -f "$VENV_PATH/bin/activate" ]; then
    echo "ERROR: VENV_PATH/bin/activate not found: $VENV_PATH/bin/activate" >&2
    exit 2
  fi
  # shellcheck disable=SC1090
  source "$VENV_PATH/bin/activate"
fi
set -u

if ! command -v vllm >/dev/null 2>&1; then
  echo "ERROR: 'vllm' command not found in PATH. Activate your Python venv or pass VENV_PATH=/path/to/venv." >&2
  exit 2
fi

if [ "${CLEAR_PROXY:-1}" = "1" ]; then
  export http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY=
  export no_proxy="*" NO_PROXY="*"
fi

# 可选自定义算子 / overlay 路径（存在才加入环境，避免硬编码机房绝对路径）
PROLOG_VENDOR="${PROLOG_VENDOR:-}"
KPOOL_VENDOR="${KPOOL_VENDOR:-}"
RKDA_VENDOR="${RKDA_VENDOR:-}"
if [ -z "${FLA_VENDOR:-}" ]; then
  FLA_VENDOR=$(python3 - <<'PY' 2>/dev/null || true
import importlib.util as u
from pathlib import Path
spec = u.find_spec("fla_npu")
if spec and spec.origin:
    p = Path(spec.origin).parent / "opp/vendors/fla_npu_transformer"
    if p.is_dir():
        print(p)
PY
)
fi

CUSTOM_OPP_LIST=()
CUSTOM_LIB_LIST=()
for vdir in "$RKDA_VENDOR" "$PROLOG_VENDOR" "$KPOOL_VENDOR" "${FLA_VENDOR:-}"; do
  if [ -n "$vdir" ] && [ -d "$vdir" ]; then
    CUSTOM_OPP_LIST+=("$vdir")
    if [ -d "$vdir/op_api/lib" ]; then
      CUSTOM_LIB_LIST+=("$vdir/op_api/lib")
    fi
  fi
done
if [ "${#CUSTOM_OPP_LIST[@]}" -gt 0 ]; then
  OPP_JOINED=$(IFS=:; echo "${CUSTOM_OPP_LIST[*]}")
  export ASCEND_CUSTOM_OPP_PATH="${OPP_JOINED}${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
fi
if [ "${#CUSTOM_LIB_LIST[@]}" -gt 0 ]; then
  LIB_JOINED=$(IFS=:; echo "${CUSTOM_LIB_LIST[*]}")
  export LD_LIBRARY_PATH="${LIB_JOINED}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# PY_OVERLAY_DIR 默认指向本仓库内目录；设为空串或 USE_PY_OVERLAY=0 可彻底绕开 sitecustomize
PY_OVERLAY_DIR="${PY_OVERLAY_DIR:-$BACKUP_ROOT/code_and_ops/py_overlay}"
USE_PY_OVERLAY="${USE_PY_OVERLAY:-1}"
VLLM_ASCEND_P0_DIR="${VLLM_ASCEND_P0_DIR:-}"
MEGAMOE_SHIM_DIR="${MEGAMOE_SHIM_DIR:-}"
if [ -n "$MEGAMOE_SHIM_DIR" ] && [ -d "$MEGAMOE_SHIM_DIR" ]; then
  export MEGAMOE_SHIM_DIR
fi

EXTRA_PY_PATHS=()
if [ "$USE_PY_OVERLAY" = "1" ] && [ -n "$PY_OVERLAY_DIR" ] && [ -d "$PY_OVERLAY_DIR" ]; then
  EXTRA_PY_PATHS+=("$PY_OVERLAY_DIR")
fi
if [ -n "$VLLM_ASCEND_P0_DIR" ] && [ -d "$VLLM_ASCEND_P0_DIR" ]; then
  EXTRA_PY_PATHS+=("$VLLM_ASCEND_P0_DIR")
fi
if [ "${#EXTRA_PY_PATHS[@]}" -gt 0 ]; then
  PY_JOINED=$(IFS=:; echo "${EXTRA_PY_PATHS[*]}")
  export PYTHONPATH="${PY_JOINED}${PYTHONPATH:+:$PYTHONPATH}"
fi

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${HOME:-/tmp}/.cache/torch_extensions_megamoe}"
export MEGAMOE_USE_BUILTIN_23="${MEGAMOE_USE_BUILTIN_23:-1}"
mkdir -p "$TORCH_EXTENSIONS_DIR"

# 在线量化开关（仅在加载 py_overlay 时生效）：
#   默认全在线量化：MoE W4A8_NZ + KDA W8A8_NZ + Target/Draft lm_head W8A8_NZ
#   纯无损权重模式：设 GLM5_MOE_W4A8=0 GLM5_KDA_LINEAR_OPT=none GLM5_LMHEAD_W8A8=none
export GLM5_KDA_LINEAR_OPT="${GLM5_KDA_LINEAR_OPT:-w8a8_nz}"
export GLM5_MOE_W4A8="${GLM5_MOE_W4A8:-1}"
export GLM5_LMHEAD_W8A8="${GLM5_LMHEAD_W8A8:-target_draft}"

# 无损算子与 P0 MRv2 调度优化开关
export GLM5_EH_PROJ_NZ="${GLM5_EH_PROJ_NZ:-1}"
export GLM5_FAST_MOE_ADD="${GLM5_FAST_MOE_ADD:-1}"
export KPOOL_DYNAMIC_SHARD="${KPOOL_DYNAMIC_SHARD:-1}"
export VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC="${VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC:-1}"
export VLLM_ASCEND_ISOLATE_MAIN_THREAD="${VLLM_ASCEND_ISOLATE_MAIN_THREAD:-1}"

export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-1}"
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1024}"
export HCCL_TRANSFER_TIMEOUT="${HCCL_TRANSFER_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

TP_SIZE="${TP_SIZE:-4}"
DP_SIZE="${DP_SIZE:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-270000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
MTP_NUM_TOKENS="${MTP_NUM_TOKENS:-3}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-int8}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-int8}"
ENABLE_SK="${ENABLE_SK:-0}"

if [ -n "${ADDCFG:-}" ]; then
  EFFECTIVE_ADDCFG="$ADDCFG"
else
  EFFECTIVE_ADDCFG='{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"scheduler_config":{"enable_balance_scheduling":true},"enable_fused_mc2":2,"mc2_comm_alg":"fullmesh_v2","weight_nz_mode":2}'
  if [ "$ENABLE_SK" = "1" ]; then
    EFFECTIVE_ADDCFG='{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"scheduler_config":{"enable_balance_scheduling":true},"enable_fused_mc2":2,"mc2_comm_alg":"fullmesh_v2","weight_nz_mode":2,"ascend_compilation_config":{"enable_static_kernel":true,"enable_super_kernel":true}}'
  fi
fi

echo "=== PREFLIGHT ==="
echo "MODEL_PATH=$MODEL_PATH HOST=$HOST PORT=$PORT SERVED_NAME=$SERVED_NAME"
echo "DP=$DP_SIZE TP=$TP_SIZE MAX_MODEL_LEN=$MAX_MODEL_LEN MAX_NUM_SEQS=$MAX_NUM_SEQS MAX_BATCH=$MAX_NUM_BATCHED_TOKENS MTP=$MTP_NUM_TOKENS"
echo "QUANT_FLAGS: MOE_W4A8=$GLM5_MOE_W4A8 KDA=$GLM5_KDA_LINEAR_OPT LMHEAD=$GLM5_LMHEAD_W8A8 KV=$KV_CACHE_DTYPE INDEXER_KV=$INDEXER_KV_DTYPE"
echo "OPT_FLAGS: EH_PROJ_NZ=$GLM5_EH_PROJ_NZ FAST_MOE_ADD=$GLM5_FAST_MOE_ADD KPOOL_SHARD=$KPOOL_DYNAMIC_SHARD P0_SYNC=$VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC P0_CPU=$VLLM_ASCEND_ISOLATE_MAIN_THREAD"
echo "PYTHONPATH=${PYTHONPATH:-<default>}"
python3 - <<'PY' || true
import vllm_ascend
print("ACTIVE_VLLM_ASCEND=", vllm_ascend.__file__)
PY

exec vllm serve "$MODEL_PATH" \
  --host "$HOST" --port "$PORT" --served-model-name "$SERVED_NAME" \
  --dtype bfloat16 --quantization ascend \
  --tensor-parallel-size "$TP_SIZE" --data-parallel-size "$DP_SIZE" --enable-expert-parallel \
  --enable-prefix-caching --mamba-cache-mode align \
  --speculative-config "{\"method\":\"glm5_next_mtp\",\"num_speculative_tokens\":$MTP_NUM_TOKENS}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1}' \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --generation-config vllm --seed 20261029 \
  --safetensors-load-strategy prefetch --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0}' --api-server-count 1 \
  --async-scheduling --all2all-backend allgather_reducescatter \
  --attention-config "{\"indexer_kv_dtype\":\"$INDEXER_KV_DTYPE\"}" \
  --additional-config "$EFFECTIVE_ADDCFG"
