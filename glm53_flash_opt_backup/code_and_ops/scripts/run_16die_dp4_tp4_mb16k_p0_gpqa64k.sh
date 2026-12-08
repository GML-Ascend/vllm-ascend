#!/usr/bin/env bash
set -u

EXP_DIR=/workspace/glm53_opt/exp_16die_dp4_tp4_mb16k_p0_gpqa64k
NFS_MIRROR=/data_work/liangliang/glm53_opt_backup_20261204/results/exp_16die_dp4_tp4_mb16k_p0_gpqa64k
mkdir -p "$EXP_DIR" "$NFS_MIRROR"

SERVE_LOG="$EXP_DIR/serve.out"
rm -f "$SERVE_LOG"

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
export TORCH_EXTENSIONS_DIR=/root/torch_extensions_megamoe
export MEGAMOE_USE_BUILTIN_23=1
mkdir -p "$TORCH_EXTENSIONS_DIR"

export ASCEND_CUSTOM_OPP_PATH="$RKDA_V:$PROLOG_V:$KPOOL_V:$FLA_V"
export LD_LIBRARY_PATH="$RKDA_V/op_api/lib:$PROLOG_V/op_api/lib:$KPOOL_V/op_api/lib:$FLA_V/op_api/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/workspace/ops-transformer-cann91/.run_c91/py_overlay:/workspace/glm53_opt/vllm_ascend_p0:${PYTHONPATH:-}"

export GLM5_KDA_LINEAR_OPT=w8a8_nz
export GLM5_MOE_W4A8=1
export GLM5_LMHEAD_W8A8=target_draft
export GLM5_EH_PROJ_NZ=1
export GLM5_FAST_MOE_ADD=1
export VLLM_ASCEND_SKIP_GLM5_MTP_CPU_SYNC=1
export VLLM_ASCEND_ISOLATE_MAIN_THREAD=1

export KPOOL_DYNAMIC_SHARD=1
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

SERVER_PGID=""
cleanup() {
  echo "=== CLEANUP ($(date '+%F %T')) ==="
  cp -a "$EXP_DIR/evalscope_gpqa64k.log" "$NFS_MIRROR/" 2>/dev/null || true
  cp -a "$EXP_DIR/driver.log" "$NFS_MIRROR/" 2>/dev/null || true
  find "$EXP_DIR/evalscope_gpqa64k" -name "gpqa_diamond.json" -exec cp -a {} "$NFS_MIRROR/" \; 2>/dev/null || true
  if [ -n "$SERVER_PGID" ]; then
    kill -TERM -"$SERVER_PGID" 2>/dev/null || true
    sleep 5
    kill -KILL -"$SERVER_PGID" 2>/dev/null || true
  fi
  pkill -9 -f "vllm serve /data_work/models/GLM-5.3-Flash-w8a8" 2>/dev/null || true
  pkill -9 -f "VLLM::APIServer" 2>/dev/null || true
  pkill -9 -f "[V]llmWorker" 2>/dev/null || true
  pkill -9 -f "[E]ngineCore" 2>/dev/null || true
  sleep 5
}
trap cleanup EXIT

echo "=== START 16-DIE DP4 TP4 P0 SERVER FOR GPQA-DIAMOND 64K ($(date '+%F %T')) ==="
setsid vllm serve /data_work/models/GLM-5.3-Flash-w8a8 \
  --host 0.0.0.0 --port 9200 --served-model-name glm53-mk34 \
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
  --additional-config "$ADDCFG" > "$SERVE_LOG" 2>&1 < /dev/null &
SERVER_PID=$!
SERVER_PGID=$(ps -o pgid= -p "$SERVER_PID" | tr -d ' ')
echo "Started vllm serve PID=$SERVER_PID PGID=$SERVER_PGID"

READY=0
for i in $(seq 1 720); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null || grep -q "EngineCore failed to start" "$SERVE_LOG" 2>/dev/null; then
    echo "SERVER_EXITED_EARLY"
    tail -n 80 "$SERVE_LOG"
    exit 1
  fi
  if curl -sf http://127.0.0.1:9200/health >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 5
done
if [ "$READY" != "1" ]; then
  echo "SERVER_HEALTH_TIMEOUT"
  tail -n 80 "$SERVE_LOG"
  exit 1
fi
echo "=== SERVER_READY ($(date '+%F %T')) ==="

echo "=== EVALSCOPE GPQA-DIAMOND (198 Q, max_tokens=65536, temp=0.6, top_p=0.95, seed=42) ($(date '+%F %T')) ==="
rm -rf "$EXP_DIR/evalscope_gpqa64k"
/data_work/venvs/evalscope/bin/evalscope eval \
  --model glm53-mk34 \
  --api-url http://127.0.0.1:9200/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets gpqa_diamond \
  --dataset-args '{"gpqa_diamond": {"dataset_id": "/data_work/liangliang/glm53/datasets/gpqa_diamond_only"}}' \
  --eval-batch-size 64 \
  --seed 42 \
  --generation-config '{"temperature": 0.6, "top_p": 0.95, "max_tokens": 65536, "timeout": 3600}' \
  --work-dir "$EXP_DIR/evalscope_gpqa64k" > "$EXP_DIR/evalscope_gpqa64k.log" 2>&1

echo "=== GPQA64K_EVAL_DONE ($(date '+%F %T')) ==="
tail -n 35 "$EXP_DIR/evalscope_gpqa64k.log"
