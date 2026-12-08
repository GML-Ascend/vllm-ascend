#!/usr/bin/env bash
# GLM-5.3-Flash Atlas A3 16-die 最优配置一键拉起脚本（常驻服务，不自动释放）
# 配置：DP4 TP4 + EP16 + max_num_batched_tokens=16384 + P0-1/3/4 MRv2 调度优化（无 EPLB、无 SK）
# 实测：全量 34 项长上下文平均 1.48x 天宽单机（hit90 1.93x，c64_32k_hit90 2011.27 tok/s），
#       GSM8K 100 题 98.0%，GPQA-Diamond 198 题 88.89%（未截断 190 题 92.63%）
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/data_work/models/GLM-5.3-Flash-w8a8}"
PORT="${PORT:-9200}"
SERVED_NAME="${SERVED_NAME:-glm53-mk34}"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1 || true
source /data_work/liangliang/glm53/venv_034/bin/activate
set -u

export http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY=
export no_proxy="*" NO_PROXY="*"

MK=/data_work/liangliang/glm53/mk34
PROLOG_V=$MK/install_prolog/vendors/mkfix_transformer
KPOOL_V=$MK/install_kpool/vendors/kpool_transformer
RKDA_V=/workspace/ops-transformer-cann91/.run_c91/install_rkda_b2v5/vendors/rkda_opt_transformer_transformer
FLA_V=$(python -c 'import importlib.util as u; from pathlib import Path; print(Path(u.find_spec("fla_npu").origin).parent / "opp/vendors/fla_npu_transformer")')

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export MEGAMOE_SHIM_DIR=/workspace/ops-transformer-cann91/.run_c91/pyshim_megamoe
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/root/torch_extensions_megamoe}"
export MEGAMOE_USE_BUILTIN_23=1
mkdir -p "$TORCH_EXTENSIONS_DIR"

export ASCEND_CUSTOM_OPP_PATH="$RKDA_V:$PROLOG_V:$KPOOL_V:$FLA_V"
export LD_LIBRARY_PATH="$RKDA_V/op_api/lib:$PROLOG_V/op_api/lib:$KPOOL_V/op_api/lib:$FLA_V/op_api/lib:${LD_LIBRARY_PATH:-}"
# 优先加载 py_overlay 与带 P0-1/3/4 补丁的 vllm_ascend_p0（若直接安装 perf/glm53-p0-mrv2-sched-opt 分支则无需 vllm_ascend_p0）
export PYTHONPATH="/workspace/ops-transformer-cann91/.run_c91/py_overlay:/workspace/glm53_opt/vllm_ascend_p0:${PYTHONPATH:-}"

# 在线量化开关（若需纯无损 W8A8，可将以下前三项设为 0 / none）
export GLM5_KDA_LINEAR_OPT="${GLM5_KDA_LINEAR_OPT:-w8a8_nz}"
export GLM5_MOE_W4A8="${GLM5_MOE_W4A8:-1}"
export GLM5_LMHEAD_W8A8="${GLM5_LMHEAD_W8A8:-target_draft}"

# 无损算子与 P0 MRv2 调度优化开关
export GLM5_EH_PROJ_NZ=1
export GLM5_FAST_MOE_ADD=1
export KPOOL_DYNAMIC_SHARD=1
export VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC=1
export VLLM_ASCEND_ISOLATE_MAIN_THREAD=1

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export HCCL_TRANSFER_TIMEOUT=600
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1

ADDCFG='{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"scheduler_config":{"enable_balance_scheduling":true},"enable_fused_mc2":2,"mc2_comm_alg":"fullmesh_v2","weight_nz_mode":2}'

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 --port "$PORT" --served-model-name "$SERVED_NAME" \
  --dtype bfloat16 --quantization ascend \
  --tensor-parallel-size 4 --data-parallel-size 4 --enable-expert-parallel \
  --enable-prefix-caching --mamba-cache-mode align \
  --speculative-config '{"method":"glm5_next_mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1}' \
  --max-model-len 270000 --max-num-seqs 32 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --generation-config vllm --seed 20261029 \
  --safetensors-load-strategy prefetch --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0}' --api-server-count 1 \
  --async-scheduling --all2all-backend allgather_reducescatter \
  --attention-config '{"indexer_kv_dtype":"int8"}' \
  --additional-config "$ADDCFG"
