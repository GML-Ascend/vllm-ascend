#!/usr/bin/env bash
set -u

EXP_DIR=/workspace/glm53_opt/exp_16die_sk_full
TK_DIR=/workspace/ops-transformer-cann91/.run_c91/tk_client
mkdir -p "$EXP_DIR"

SERVE_LOG="$EXP_DIR/serve.out"
SUMMARY_TSV="$EXP_DIR/full_summary.tsv"
rm -f "$SERVE_LOG"
printf "name\tinput_len\thit\tconcurrency\tdata_num\tstatus\toutput_tps\te2e_tps\tduration_s\tttft_ms\ttpot_ms\titl_ms\tavg_out_len\tfail_cnt\n" > "$SUMMARY_TSV"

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
export PYTHONPATH="/workspace/ops-transformer-cann91/.run_c91/py_overlay:${PYTHONPATH:-}"

export GLM5_KDA_LINEAR_OPT=w8a8_nz
export GLM5_MOE_W4A8=1
export GLM5_LMHEAD_W8A8=target_draft
export GLM5_EH_PROJ_NZ=1
export GLM5_FAST_MOE_ADD=1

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

ADDCFG='{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true,"scheduler_config":{"enable_balance_scheduling":true},"enable_fused_mc2":2,"mc2_comm_alg":"fullmesh_v2","weight_nz_mode":2,"ascend_compilation_config":{"enable_static_kernel":true,"enable_super_kernel":true}}'

SERVER_PGID=""
cleanup() {
  echo "=== CLEANUP ($(date '+%F %T')) ==="
  if [ -n "$SERVER_PGID" ]; then
    kill -TERM -"$SERVER_PGID" 2>/dev/null || true
    sleep 5
    kill -KILL -"$SERVER_PGID" 2>/dev/null || true
  fi
  pkill -9 -f "vllm serve /data_work/models/GLM-5.3-Flash-w8a8" 2>/dev/null || true
  pkill -9 -f "[V]llmWorker" 2>/dev/null || true
  pkill -9 -f "[E]ngineCore" 2>/dev/null || true
  sleep 5
}
trap cleanup EXIT

echo "=== START 16-DIE SK+SUPERKERNEL SERVER ($(date '+%F %T')) ==="
setsid vllm serve /data_work/models/GLM-5.3-Flash-w8a8 \
  --host 0.0.0.0 --port 9200 --served-model-name glm53-mk34 \
  --dtype bfloat16 --quantization ascend \
  --tensor-parallel-size 2 --data-parallel-size 8 --enable-expert-parallel \
  --enable-prefix-caching --mamba-cache-mode align \
  --speculative-config '{"method":"glm5_next_mtp","num_speculative_tokens":3}' \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_num_of_warmups":1}' \
  --max-model-len 270000 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8 \
  --generation-config vllm --seed 20261029 \
  --safetensors-load-strategy prefetch --trust-remote-code \
  --limit-mm-per-prompt '{"image":0,"video":0}' --api-server-count 4 \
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
grep -E "Static kernel compilation|AscendCompiler hash factors|Available KV cache memory|NPU KV cache size" "$SERVE_LOG" | head -n 20 || true

echo "=== STEP 3: EVALSCOPE GSM8K 100-Q SMOKE ($(date '+%F %T')) ==="
SMOKE_LOG="$EXP_DIR/evalscope_sk_smoke.log"
rm -rf "$EXP_DIR/evalscope_sk_smoke"
/data_work/venvs/evalscope/bin/evalscope eval \
  --model glm53-mk34 \
  --api-url http://127.0.0.1:9200/v1 \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets gsm8k \
  --dataset-args '{"gsm8k": {"local_path": "/workspace/glm53_opt/gsm8k_local", "subset_list": ["default"], "few_shot_num": 0}}' \
  --limit 100 \
  --eval-batch-size 64 \
  --generation-config '{"temperature": 0.0, "max_tokens": 2048}' \
  --work-dir "$EXP_DIR/evalscope_sk_smoke" > "$SMOKE_LOG" 2>&1
SMOKE_RC=$?
if [ "$SMOKE_RC" != "0" ]; then
  echo "EVALSCOPE_SMOKE_FAILED rc=$SMOKE_RC"
  tail -n 40 "$SMOKE_LOG"
  exit 1
fi
python3 - "$EXP_DIR/evalscope_sk_smoke" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
reports = list(root.rglob("*.json"))
accs = []
for p in reports:
    if "reports" in p.parts:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            s = json.dumps(d)
            import re
            for m in re.findall(r'"score":\s*([\d.]+)', s):
                accs.append(float(m))
        except Exception:
            pass
print("SMOKE_SCORES:", accs)
if not accs or max(accs) < 0.92:
    print("SMOKE_ACCURACY_TOO_LOW")
    sys.exit(2)
PY

echo "=== STEP 4: FULL 38-CASE BENCHMARK ($(date '+%F %T')) ==="
cd "$TK_DIR"
export PATH="/data_work/liangliang/glm53/venv_eval/bin:$PATH"
export PYTHONPATH="/tmp/codex_tiankuan_matrix_20261128/site-packages"

run_one_case() {
  local name="$1" in_len="$2" hit="$3" cc="$4" dnum="$5"
  local log="$EXP_DIR/${name}.log"
  local pre_lines=0
  if [ -f "$TK_DIR/aisbench_result.csv" ]; then
    pre_lines=$(wc -l < "$TK_DIR/aisbench_result.csv")
  fi
  echo "=== RUN CASE: $name (in=$in_len, hit=$hit, c=$cc, N=$dnum) $(date '+%F %T') ==="
  local rc=0
  if [ "$hit" = "0" ]; then
    python aisbench_test.py --input_len "$in_len" --output_len 1024 --data_num "$dnum" --concurrency "$cc" \
      --test_type stream --dataset_type normal --seed 1028 --dp 8 --npu_num 1 --repeat 1 > "$log" 2>&1 || rc=$?
  else
    python aisbench_test.py --input_len "$in_len" --output_len 1024 --data_num "$dnum" --concurrency "$cc" \
      --test_type stream --dataset_type prefix_cache --prefix_num 1 --repeat_rate "$hit" \
      --prefix_test --seed 1028 --dp 8 --npu_num 1 --repeat 1 > "$log" 2>&1 || rc=$?
  fi
  local post_lines=0
  if [ -f "$TK_DIR/aisbench_result.csv" ]; then
    post_lines=$(wc -l < "$TK_DIR/aisbench_result.csv")
  fi
  python - "$name" "$in_len" "$hit" "$cc" "$dnum" "$rc" "$pre_lines" "$post_lines" "$TK_DIR/aisbench_result.csv" "$log" "$SUMMARY_TSV" <<'PY'
import csv, re, sys
from pathlib import Path
name, in_len, hit, cc, dnum, rc, pre_l, post_l, csv_path, log_path, out_tsv = sys.argv[1:]
rc, pre_l, post_l = int(rc), int(pre_l), int(post_l)
log_txt = Path(log_path).read_text(encoding="utf-8", errors="replace") if Path(log_path).exists() else ""
itl_matches = re.findall(r"ITL\s*│\s*total\s*│\s*([\d.]+)\s*ms", log_txt)
itl_ms = itl_matches[-1] if itl_matches else "NA"
fail_matches = re.findall(r"FAIL=(\d+)", log_txt)
fail_cnt = fail_matches[-1] if fail_matches else "NA"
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
line = "\t".join([name, in_len, hit, cc, dnum, status, out_tps, e2e_tps, dur, ttft, tpot, itl_ms, avg_out, fail_cnt])
with open(out_tsv, "a", encoding="utf-8") as f:
    f.write(line + "\n")
print("SUMMARY_ROW:", line)
PY
}

# 1) Short decode (4 cases)
run_one_case "c1_100_hit0"    100 0 1  4
run_one_case "c16_100_hit0"   100 0 16 64
run_one_case "c32_100_hit0"   100 0 32 128
run_one_case "c64_100_hit0"   100 0 64 128

# 2) Long hit90 (17 cases)
run_one_case "c1_32k_hit90"   32768 0.9 1  4
run_one_case "c4_32k_hit90"   32768 0.9 4  16
run_one_case "c16_32k_hit90"  32768 0.9 16 64
run_one_case "c32_32k_hit90"  32768 0.9 32 128
run_one_case "c64_32k_hit90"  32768 0.9 64 128

run_one_case "c1_64k_hit90"   65536 0.9 1  4
run_one_case "c4_64k_hit90"   65536 0.9 4  16
run_one_case "c16_64k_hit90"  65536 0.9 16 64
run_one_case "c32_64k_hit90"  65536 0.9 32 128
run_one_case "c64_64k_hit90"  65536 0.9 64 128

run_one_case "c1_128k_hit90"  131072 0.9 1  4
run_one_case "c4_128k_hit90"  131072 0.9 4  16
run_one_case "c8_128k_hit90"  131072 0.9 8  32
run_one_case "c16_128k_hit90" 131072 0.9 16 64

run_one_case "c1_256k_hit90"  262144 0.9 1  4
run_one_case "c4_256k_hit90"  262144 0.9 4  16
run_one_case "c8_256k_hit90"  262144 0.9 8  32

# 3) Long hit0 (17 cases)
run_one_case "c1_32k_hit0"    32768 0 1  4
run_one_case "c4_32k_hit0"    32768 0 4  16
run_one_case "c16_32k_hit0"   32768 0 16 64
run_one_case "c32_32k_hit0"   32768 0 32 128
run_one_case "c64_32k_hit0"   32768 0 64 128

run_one_case "c1_64k_hit0"    65536 0 1  4
run_one_case "c4_64k_hit0"    65536 0 4  16
run_one_case "c16_64k_hit0"   65536 0 16 64
run_one_case "c32_64k_hit0"   65536 0 32 128
run_one_case "c64_64k_hit0"   65536 0 64 128

run_one_case "c1_128k_hit0"   131072 0 1  4
run_one_case "c4_128k_hit0"   131072 0 4  16
run_one_case "c8_128k_hit0"   131072 0 8  32
run_one_case "c16_128k_hit0"  131072 0 16 64

run_one_case "c1_256k_hit0"   262144 0 1  4
run_one_case "c4_256k_hit0"   262144 0 4  16
run_one_case "c8_256k_hit0"   262144 0 8  32

echo "=== ALL_38_CASES_DONE ($(date '+%F %T')) ==="
