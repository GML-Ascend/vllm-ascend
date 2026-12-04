#!/usr/bin/env bash
set -u

TAG=${1:?Usage: $0 <8die_tp8_base|8die_tp8_mc2_v2|8die_tp4_pcp2>}
TP=${TP:-8}
PCP=${PCP:-1}
DP=${DP:-1}
USE_MC2=${USE_MC2:-0}
MC2_MIN_ROWS=${MC2_MIN_ROWS:-4}
MC2_ZERO_COPY=${MC2_ZERO_COPY:-1}
SKIP_DCACHE=${SKIP_DCACHE:-1}
MAX_SEQS=${MAX_SEQS:-64}
MAX_BATCH=${MAX_BATCH:-32768}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-140000}
GMEM=${GMEM:-0.90}
MTP_N=${MTP_N:-3}
LOCAL_ARGMAX=${LOCAL_ARGMAX:-0}
DRAFT_LMHEAD_INT8=${DRAFT_LMHEAD_INT8:-0}
KDA_LINEAR_OPT=${KDA_LINEAR_OPT:-0}
MOE_W4A8=${MOE_W4A8:-0}
LMHEAD_W8A8=${LMHEAD_W8A8:-0}
FAST_MOE_ADD=${FAST_MOE_ADD:-0}
EH_PROJ_NZ=${EH_PROJ_NZ:-0}
MEGAMOE_COMBINE_COMM_MODE=${MEGAMOE_COMBINE_COMM_MODE:-}
REJECTION_METHOD=${REJECTION_METHOD:-standard}
POSTERIOR_THRESHOLD=${POSTERIOR_THRESHOLD:-0.95}
POSTERIOR_ALPHA=${POSTERIOR_ALPHA:-0.4}
HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1024}
API_SERVERS=${API_SERVERS:-1}
ENFORCE_EAGER=${ENFORCE_EAGER:-0}
FUSED_MC2=${FUSED_MC2:-0}
MC2_COMM_ALG=${MC2_COMM_ALG:-""}
SHARED_EXP_DP=${SHARED_EXP_DP:-true}
OVERLAP_SHARED=${OVERLAP_SHARED:-true}
ENABLE_FLASHCOMM1=${ENABLE_FLASHCOMM1:-true}
ENABLE_MLAPO=${ENABLE_MLAPO:-false}
QUANT_AR=${QUANT_AR:-false}
WEIGHT_NZ_MODE=${WEIGHT_NZ_MODE:-""}
FORCE_BF16_NZ=${FORCE_BF16_NZ:-0}
USE_REPLAYSSM=${USE_REPLAYSSM:-0}
RECOVERSSM_A3_OPT=${RECOVERSSM_A3_OPT:-0}
RKDA_OPP_DIR=${RKDA_OPP_DIR:-""}
LMHEAD_TP=${LMHEAD_TP:-1}
EMBED_TP=${EMBED_TP:-1}
KDA_ZERO_COPY=${KDA_ZERO_COPY:-0}
ENTROPY_VERIFY=${ENTROPY_VERIFY:-0}
BLOCK_VERIFY=${BLOCK_VERIFY:-0}
DYNAMIC_EPLB=${DYNAMIC_EPLB:-0}
REDUNDANT_EXPERTS=${REDUNDANT_EXPERTS:-8}
SUPER_KERNEL=${SUPER_KERNEL:-false}
HEALTH_WAIT_STEPS=${HEALTH_WAIT_STEPS:-360}
GSM8K_LIMIT=${GSM8K_LIMIT:-0}
GSM8K_MAX_TOKENS=${GSM8K_MAX_TOKENS:-2048}
COMBINE_QUANT_MODE=${COMBINE_QUANT_MODE:-0}
BATCH_SHARDED_SAMPLING=${BATCH_SHARDED_SAMPLING:-0}
CASES=${CASES-"c32_32k_hit0 c1_128k_hit0 c8_128k_hit0 c8_128k_hit90"}

EXP_DIR="/workspace/ops-transformer-cann91/.run_c91/exp_8die/$TAG"
TK_DIR="/workspace/ops-transformer-cann91/.run_c91/tk_client"
mkdir -p "$EXP_DIR"

SERVE_LOG="$EXP_DIR/serve.out"
SUMMARY_TSV="$EXP_DIR/probe_summary.tsv"
rm -f "$SERVE_LOG"
printf "name\tinput_len\thit\tconcurrency\tdata_num\tstatus\toutput_tps\te2e_tps\tduration_s\tttft_ms\ttpot_ms\titl_ms\tavg_out_len\tfail_cnt\thit_info\n" > "$SUMMARY_TSV"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh >/dev/null 2>&1 || true
source /data_work/liangliang/glm53/venv_034/bin/activate
set -u

export http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY=
export no_proxy="*" NO_PROXY="*"

# Strict 8-die isolation: default die 0..7, leaving 8..15 for others
export ASCEND_RT_VISIBLE_DEVICES=${DEVICES:-0,1,2,3,4,5,6,7}

MK=/data_work/liangliang/glm53/mk34
PROLOG_V=$MK/install_prolog/vendors/mkfix_transformer
KPOOL_V=$MK/install_kpool/vendors/kpool_transformer
FLA_V=$(python -c 'import importlib.util as u; from pathlib import Path; print(Path(u.find_spec("fla_npu").origin).parent / "opp/vendors/fla_npu_transformer")')

MEGAMOE_OPP_DIR=${MEGAMOE_OPP_DIR:-""}
if [ "$FUSED_MC2" = "2" ] || [ "$FUSED_MC2" = "3" ]; then
  export MEGAMOE_SHIM_DIR=/workspace/ops-transformer-cann91/.run_c91/pyshim_megamoe
  export TORCH_EXTENSIONS_DIR=/root/torch_extensions_megamoe
  export MEGAMOE_USE_BUILTIN_23=${MEGAMOE_USE_BUILTIN_23:-0}
  mkdir -p "$TORCH_EXTENSIONS_DIR"
fi

if [ "$USE_MC2" = "1" ]; then
  MC2_V=/workspace/ops-transformer-cann91/.run_c91/install_aiv_direct/vendors/custom_transformer
  export TORCH_EXTENSIONS_DIR=/root/torch_extensions_aiv_direct
  export ASCEND_CUSTOM_OPP_PATH="$PROLOG_V:$KPOOL_V:$MC2_V:$FLA_V"
  export LD_LIBRARY_PATH="$MC2_V/op_api/lib:$PROLOG_V/op_api/lib:$KPOOL_V/op_api/lib:$FLA_V/op_api/lib:${LD_LIBRARY_PATH:-}"
  export MEGAKERNEL_AIV_DIRECT=1
  export MEGAKERNEL_REPLICATED_SHARED=1
  export MEGAKERNEL_SKIP_ENTRY_DCACHE="$SKIP_DCACHE"
  export MC2_MTPGRAPH_OVERLAY=1
  export MC2_ZERO_COPY_STATE="$MC2_ZERO_COPY"
  export MC2_MTPGRAPH_MIN_ROWS="$MC2_MIN_ROWS"
  export PYTHONPATH="/workspace/ops-transformer-cann91/.run_c91/py_overlay:/workspace/ops-transformer-cann91/.run_c91/pylib312:${PYTHONPATH:-}"
else
  export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-/root/torch_extensions_c91}
  if [ -n "$MEGAMOE_OPP_DIR" ]; then
    MM_V="$MEGAMOE_OPP_DIR/vendors/megamoe_transformer_transformer"
    export ASCEND_CUSTOM_OPP_PATH="$MM_V:$PROLOG_V:$KPOOL_V:$FLA_V"
    export LD_LIBRARY_PATH="$MM_V/op_api/lib:$PROLOG_V/op_api/lib:$KPOOL_V/op_api/lib:$FLA_V/op_api/lib:${LD_LIBRARY_PATH:-}"
  else
    export ASCEND_CUSTOM_OPP_PATH="$PROLOG_V:$KPOOL_V:$FLA_V"
    export LD_LIBRARY_PATH="$PROLOG_V/op_api/lib:$KPOOL_V/op_api/lib:$FLA_V/op_api/lib:${LD_LIBRARY_PATH:-}"
  fi
  unset MC2_MTPGRAPH_OVERLAY MC2_ZERO_COPY_STATE MEGAKERNEL_AIV_DIRECT MEGAKERNEL_SKIP_ENTRY_DCACHE || true
  export PYTHONPATH="/workspace/ops-transformer-cann91/.run_c91/py_overlay:${PYTHONPATH:-}"
fi
mkdir -p "$TORCH_EXTENSIONS_DIR"

if [ -n "$RKDA_OPP_DIR" ]; then
  RKDA_V="$RKDA_OPP_DIR/vendors/rkda_opt_transformer_transformer"
  export ASCEND_CUSTOM_OPP_PATH="$RKDA_V:${ASCEND_CUSTOM_OPP_PATH:-}"
  export LD_LIBRARY_PATH="$RKDA_V/op_api/lib:${LD_LIBRARY_PATH:-}"
fi
export KPOOL_DYNAMIC_SHARD=1
if [ "$FORCE_BF16_NZ" != "0" ]; then
  export GLM5_FORCE_BF16_NZ="$FORCE_BF16_NZ"
else
  unset GLM5_FORCE_BF16_NZ || true
fi
if [ "$RECOVERSSM_A3_OPT" != "0" ]; then
  export GLM5_RECOVERSSM_A3_OPT="$RECOVERSSM_A3_OPT"
else
  unset GLM5_RECOVERSSM_A3_OPT || true
fi
if [ "$KDA_ZERO_COPY" != "0" ]; then
  export GLM5_KDA_ZERO_COPY_OUT="$KDA_ZERO_COPY"
else
  unset GLM5_KDA_ZERO_COPY_OUT || true
fi
if [ "$DRAFT_LMHEAD_INT8" != "0" ]; then
  export GLM5_DRAFT_LMHEAD_INT8="$DRAFT_LMHEAD_INT8"
else
  unset GLM5_DRAFT_LMHEAD_INT8 || true
fi
if [ "$KDA_LINEAR_OPT" != "0" ]; then
  export GLM5_KDA_LINEAR_OPT="$KDA_LINEAR_OPT"
else
  unset GLM5_KDA_LINEAR_OPT || true
fi
if [ "$MOE_W4A8" != "0" ]; then
  export GLM5_MOE_W4A8="$MOE_W4A8"
else
  unset GLM5_MOE_W4A8 || true
fi
if [ "$LMHEAD_W8A8" != "0" ]; then
  export GLM5_LMHEAD_W8A8="$LMHEAD_W8A8"
else
  unset GLM5_LMHEAD_W8A8 || true
fi
if [ "$FAST_MOE_ADD" != "0" ]; then
  export GLM5_FAST_MOE_ADD="$FAST_MOE_ADD"
else
  unset GLM5_FAST_MOE_ADD || true
fi
if [ "$EH_PROJ_NZ" != "0" ]; then
  export GLM5_EH_PROJ_NZ="$EH_PROJ_NZ"
else
  unset GLM5_EH_PROJ_NZ || true
fi
if [ -n "$MEGAMOE_COMBINE_COMM_MODE" ]; then
  export GLM5_MEGAMOE_COMBINE_COMM_MODE="$MEGAMOE_COMBINE_COMM_MODE"
else
  unset GLM5_MEGAMOE_COMBINE_COMM_MODE || true
fi
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE="$HCCL_BUFFSIZE"
export HCCL_TRANSFER_TIMEOUT=600
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=3600
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1

CFG="${MC2_CFG:-/workspace/ops-transformer-cann91/.run_c91/serve32k/fused_config_8dev_aiv_direct.json}"
ADDCFG_INNER="\"enable_flashcomm1\":$ENABLE_FLASHCOMM1,\"enable_cpu_binding\":true,\"multistream_overlap_shared_expert\":$OVERLAP_SHARED,\"enable_shared_expert_dp\":$SHARED_EXP_DP,\"scheduler_config\":{\"enable_balance_scheduling\":true}"
if [ "$COMBINE_QUANT_MODE" != "0" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"combine_quant_mode\":$COMBINE_QUANT_MODE"
fi
if [ "$FUSED_MC2" != "0" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"enable_fused_mc2\":$FUSED_MC2"
  if [ -n "$MC2_COMM_ALG" ]; then
    ADDCFG_INNER="$ADDCFG_INNER,\"mc2_comm_alg\":\"$MC2_COMM_ALG\""
  fi
fi
if [ "$ENABLE_MLAPO" = "true" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"enable_mlapo\":true"
fi
if [ "$QUANT_AR" = "true" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"quantized_all_reduce_config\":{\"enable\":true}"
fi
if [ "$USE_MC2" = "1" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"enable_prefill_mc2\":false,\"decode_layer_kernel_config_path\":\"$CFG\""
fi
if [ -n "$WEIGHT_NZ_MODE" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"weight_nz_mode\":$WEIGHT_NZ_MODE"
fi
if [ "$LMHEAD_TP" -gt 1 ] || [ "$EMBED_TP" -gt 1 ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"finegrained_tp_config\":{\"lmhead_tensor_parallel_size\":$LMHEAD_TP,\"embedding_tensor_parallel_size\":$EMBED_TP}"
fi
if [ "$ENTROPY_VERIFY" = "1" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"rejection_sampler_config\":{\"enable_entropy_verify\":true,\"posterior_threshold\":$POSTERIOR_THRESHOLD,\"posterior_alpha\":$POSTERIOR_ALPHA}"
elif [ "$BLOCK_VERIFY" = "1" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"rejection_sampler_config\":{\"enable_block_verify\":true}"
fi
if [ "$SUPER_KERNEL" = "true" ]; then
  ADDCFG_INNER="$ADDCFG_INNER,\"ascend_compilation_config\":{\"enable_static_kernel\":true,\"enable_super_kernel\":true}"
fi
ADDCFG="{$ADDCFG_INNER}"

EXTRA_ARGS="--async-scheduling --all2all-backend allgather_reducescatter --attention-config {\"indexer_kv_dtype\":\"int8\"}"
[ "$PCP" -gt 1 ] && EXTRA_ARGS="$EXTRA_ARGS --prefill-context-parallel-size $PCP"
[ "$BATCH_SHARDED_SAMPLING" = "1" ] && EXTRA_ARGS="$EXTRA_ARGS --enable-batch-sharded-sampling"
[ "$USE_REPLAYSSM" = "1" ] && EXTRA_ARGS="$EXTRA_ARGS --use-replayssm"
if [ "$DYNAMIC_EPLB" = "1" ]; then
  EXTRA_ARGS="$EXTRA_ARGS --enable-eplb --eplb-config {\"num_redundant_experts\":$REDUNDANT_EXPERTS,\"window_size\":500,\"step_interval\":1000}"
fi

echo "=== TAG=$TAG DEVICES=$ASCEND_RT_VISIBLE_DEVICES DP=$DP TP=$TP PCP=$PCP USE_MC2=$USE_MC2 ZERO_COPY=$MC2_ZERO_COPY SKIP_DC=$SKIP_DCACHE MAX_LEN=$MAX_MODEL_LEN FORCE_BF16_NZ=$FORCE_BF16_NZ USE_REPLAYSSM=$USE_REPLAYSSM RECOVERSSM_A3_OPT=$RECOVERSSM_A3_OPT RKDA_OPP_DIR=$RKDA_OPP_DIR LMHEAD_TP=$LMHEAD_TP EMBED_TP=$EMBED_TP DYNAMIC_EPLB=$DYNAMIC_EPLB REDUNDANT_EXPERTS=$REDUNDANT_EXPERTS ==="

SERVER_PGID=""
cleanup() {
  echo "=== CLEANUP ($TAG) PGID=$SERVER_PGID ==="
  if [ -n "$SERVER_PGID" ]; then
    kill -TERM -"$SERVER_PGID" 2>/dev/null || true
    sleep 6
    kill -KILL -"$SERVER_PGID" 2>/dev/null || true
    sleep 3
  fi
  npu-smi info | tail -n 22 || true
}
trap cleanup EXIT

COMP_ARG="--compilation-config {\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_num_of_warmups\":1}"
[ "$ENFORCE_EAGER" = "1" ] && COMP_ARG="--enforce-eager"

SPEC_INNER="\"method\":\"glm5_next_mtp\",\"num_speculative_tokens\":$MTP_N"
[ "$LOCAL_ARGMAX" = "1" ] && SPEC_INNER="$SPEC_INNER,\"use_local_argmax_reduction\":true"
[ "$REJECTION_METHOD" != "standard" ] && SPEC_INNER="$SPEC_INNER,\"rejection_sample_method\":\"$REJECTION_METHOD\""
SPEC_CFG="{$SPEC_INNER}"

setsid vllm serve /data_work/models/GLM-5.3-Flash-w8a8 \
  --host 0.0.0.0 --port 9200 --served-model-name glm53-mk34 \
  --dtype bfloat16 --quantization ascend \
  --tensor-parallel-size "$TP" --data-parallel-size "$DP" --enable-expert-parallel \
  --enable-prefix-caching --mamba-cache-mode align \
  --speculative-config "$SPEC_CFG" \
  $COMP_ARG \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens "$MAX_BATCH" \
  --gpu-memory-utilization "$GMEM" \
  --kv-cache-dtype int8 \
  --generation-config vllm --seed 20261029 \
  --safetensors-load-strategy prefetch --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0}' --api-server-count "$API_SERVERS" \
  $EXTRA_ARGS \
  --additional-config "$ADDCFG" > "$SERVE_LOG" 2>&1 &
SERVER_PID=$!
SERVER_PGID=$(ps -o pgid= -p "$SERVER_PID" | tr -d ' ')
echo "Started vllm serve PID=$SERVER_PID PGID=$SERVER_PGID"

READY=0
for i in $(seq 1 "$HEALTH_WAIT_STEPS"); do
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
echo "SERVER_READY"
grep "MC2 MTP+Graph" "$SERVE_LOG" || true

# Gate 1a: sequential (c=1) + concurrent-4 (c=4, rows=16) checks
python - <<'PY' || exit 1
import concurrent.futures, json, os, urllib.request
prompts = [
    "用一句话解释什么是推测解码。",
    "写一个Python函数计算斐波那契数列第n项。",
    "1+2+3+...+100等于多少？直接给出计算过程和答案。",
    "Ascend NPU上的ACLGraph有什么作用？",
]
def call_one(idx, p):
    req = urllib.request.Request(
        "http://127.0.0.1:9200/v1/chat/completions",
        data=json.dumps({
            "model": "glm53-mk34",
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 128,
            "temperature": 0.0,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode())
    return idx, data["choices"][0]["message"]["content"]

if os.environ.get("MC2_DEBUG_COMPARE_LAYER", "-1") == "-1":
    for idx, p in enumerate(prompts):
        _, txt = call_one(idx, p)
        print(f"[sanity c1 {idx}] {txt[:120]!r}")
        if not txt or len(txt.strip()) < 8 or txt.count("annot") >= 3:
            raise SystemExit(f"SANITY_FAIL_C1 at prompt {idx}: {txt[:120]!r}")
        if idx == 2 and "5050" not in txt:
            raise SystemExit(f"SANITY_FAIL_C1_MATH at prompt {idx}: {txt[:200]!r}")

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    futs = [ex.submit(call_one, idx, p) for idx, p in enumerate(prompts)]
    for fut in futs:
        idx, txt = fut.result()
        print(f"[sanity c4 {idx}] {txt[:120]!r}")
        if not txt or len(txt.strip()) < 8 or txt.count("annot") >= 3:
            raise SystemExit(f"SANITY_FAIL_C4 at prompt {idx}: {txt[:120]!r}")
        if idx == 2 and "5050" not in txt:
            raise SystemExit(f"SANITY_FAIL_C4_MATH at prompt {idx}: {txt[:200]!r}")
PY

cd "$TK_DIR"
export PATH=/data_work/liangliang/glm53/venv_eval/bin:$PATH
export PYTHONPATH=/tmp/codex_tiankuan_matrix_20261128/site-packages

run_probe() {
  local name="$1" in_len="$2" hit="$3" cc="$4" dnum="$5"
  local log="$EXP_DIR/${name}.log"
  local pre_lines=0
  [ -f "$TK_DIR/aisbench_result.csv" ] && pre_lines=$(wc -l < "$TK_DIR/aisbench_result.csv")
  echo "=== RUN PROBE: $name (in=$in_len, hit=$hit, c=$cc, N=$dnum) ==="
  local rc=0
  if [ "$hit" = "0" ]; then
    python aisbench_test.py --input_len "$in_len" --output_len 1024 --data_num "$dnum" --concurrency "$cc" \
      --test_type stream --dataset_type normal --seed 1028 --dp "$DP" --npu_num 1 --repeat 1 > "$log" 2>&1 || rc=$?
  else
    python aisbench_test.py --input_len "$in_len" --output_len 1024 --data_num "$dnum" --concurrency "$cc" \
      --test_type stream --dataset_type prefix_cache --prefix_num 1 --repeat_rate "$hit" \
      --prefix_test --seed 1028 --dp "$DP" --npu_num 1 --repeat 1 > "$log" 2>&1 || rc=$?
  fi
  local post_lines=0
  [ -f "$TK_DIR/aisbench_result.csv" ] && post_lines=$(wc -l < "$TK_DIR/aisbench_result.csv")
  python - "$name" "$in_len" "$hit" "$cc" "$dnum" "$rc" "$pre_lines" "$post_lines" "$TK_DIR/aisbench_result.csv" "$log" "$SUMMARY_TSV" <<'PY'
import csv, re, sys
from pathlib import Path
name, in_len, hit, cc, dnum, rc, pre_l, post_l, csv_path, log_path, out_tsv = sys.argv[1:]
rc, pre_l, post_l = int(rc), int(pre_l), int(post_l)
log_txt = Path(log_path).read_text(encoding="utf-8", errors="replace") if Path(log_path).exists() else ""
itl_m = re.findall(r"ITL\s*│\s*total\s*│\s*([\d.]+)\s*ms", log_txt)
itl_ms = itl_m[-1] if itl_m else "NA"
fail_m = re.findall(r"FAIL=(\d+)", log_txt)
fail_cnt = fail_m[-1] if fail_m else "NA"
hit_m = re.findall(r"^\d+\s+([\d.]+%)", log_txt, re.MULTILINE)
hit_info = ",".join(hit_m[-int(8):]) if hit_m else "NA"
status = "OK" if (rc == 0 and post_l > pre_l) else f"FAILED(rc={rc})"
out_tps = e2e_tps = dur = ttft = tpot = avg_out = "NA"
if post_l > pre_l and Path(csv_path).exists():
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows:
        last = rows[-1]
        out_tps = last.get("output_throughput", "NA")
        e2e_tps = last.get("E2E_throughput", "NA")
        dur = last.get("E2E_time", "NA")
        ttft = last.get("TTFT avg", "NA")
        tpot = last.get("TPOT avg", "NA")
        avg_out = last.get("output_len", "NA")
line = "\t".join([name, in_len, hit, cc, dnum, status, out_tps, e2e_tps, dur, ttft, tpot, itl_ms, avg_out, fail_cnt, hit_info])
with open(out_tsv, "a", encoding="utf-8") as f:
    f.write(line + "\n")
print("PROBE_ROW:", line)
PY
}

if [ "$GSM8K_LIMIT" -gt 0 ]; then
  echo "=== RUN GSM8K ACCURACY (limit=$GSM8K_LIMIT max_tokens=$GSM8K_MAX_TOKENS) ==="
  python /workspace/ops-transformer-cann91/.run_c91/tk_align/eval_gsm8k.py \
    --limit "$GSM8K_LIMIT" --concurrency 32 --max-tokens "$GSM8K_MAX_TOKENS" \
    --out "$EXP_DIR/gsm8k_${GSM8K_LIMIT}.json"
fi

for c in $CASES; do
  case "$c" in
    c1_100_hit0)   run_probe "c1_100_hit0"   100    0   1  3   ;;
    c16_100_hit0)  run_probe "c16_100_hit0"  100    0   16 48  ;;
    c32_100_hit0)  run_probe "c32_100_hit0"  100    0   32 96  ;;
    c64_100_hit0)  run_probe "c64_100_hit0"  100    0   64 192 ;;
    c32_32k_hit0)  run_probe "c32_32k_hit0"  32768  0   32 96  ;;
    c1_32k_hit90)  run_probe "c1_32k_hit90"  32768  0.9 1  4   ;;
    c4_32k_hit90)  run_probe "c4_32k_hit90"  32768  0.9 4  16  ;;
    c16_32k_hit90) run_probe "c16_32k_hit90" 32768  0.9 16 64  ;;
    c32_32k_hit90) run_probe "c32_32k_hit90" 32768  0.9 32 128 ;;
    c64_32k_hit90) run_probe "c64_32k_hit90" 32768  0.9 64 128 ;;
    c1_64k_hit90)  run_probe "c1_64k_hit90"  65536  0.9 1  4   ;;
    c4_64k_hit90)  run_probe "c4_64k_hit90"  65536  0.9 4  16  ;;
    c16_64k_hit90) run_probe "c16_64k_hit90" 65536  0.9 16 64  ;;
    c32_64k_hit90) run_probe "c32_64k_hit90" 65536  0.9 32 128 ;;
    c64_64k_hit90) run_probe "c64_64k_hit90" 65536  0.9 64 128 ;;
    c1_128k_hit90)  run_probe "c1_128k_hit90"  131072 0.9 1  4   ;;
    c4_128k_hit90)  run_probe "c4_128k_hit90"  131072 0.9 4  16  ;;
    c16_128k_hit90) run_probe "c16_128k_hit90" 131072 0.9 16 64  ;;
    c1_256k_hit90)  run_probe "c1_256k_hit90"  262144 0.9 1  4   ;;
    c4_256k_hit90)  run_probe "c4_256k_hit90"  262144 0.9 4  16  ;;
    c8_256k_hit90)  run_probe "c8_256k_hit90"  262144 0.9 8  32  ;;
    c64_32k_hit0)  run_probe "c64_32k_hit0"  32768  0   64 192 ;;
    c1_128k_hit0)  run_probe "c1_128k_hit0"  131072 0   1  3   ;;
    c8_128k_hit0)  run_probe "c8_128k_hit0"  131072 0   8  24  ;;
    c8_128k_hit90) run_probe "c8_128k_hit90" 131072 0.9 8  24  ;;
    *) echo "Unknown probe: $c" ;;
  esac
done

echo "PROBES_DONE ($TAG)"
cat "$SUMMARY_TSV"
