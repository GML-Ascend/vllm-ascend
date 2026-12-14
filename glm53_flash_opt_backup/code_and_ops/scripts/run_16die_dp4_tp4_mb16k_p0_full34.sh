#!/usr/bin/env bash
# 全量 34 项长上下文（32K~256K）压测脚本（自动隔离进程组，禁止全局 pkill）
# 支持：
#   1. 复用已在线服务：USE_EXISTING_SERVER=1 PORT=9200 SERVED_NAME=glm53-mk34 TK_DIR=... bash ...
#   2. 自动拉起并清理仅本脚本进程组：MODEL_PATH=... TK_DIR=... bash ...
#   3. 压测结束后保持自拉起服务继续在线：KEEP_SERVER_ALIVE=1
#   4. 跳过或自定义 GSM8K 门禁：RUN_GSM8K_GATE=0 或 GSM8K_DATASET_PATH=/path/to/gsm8k
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVE_SCRIPT="${SERVE_SCRIPT:-$SCRIPT_DIR/serve_16die_dp4_tp4_p0.sh}"

EXP_DIR="${EXP_DIR:-./exp_16die_dp4_tp4_mb16k_p0_full34}"
NFS_MIRROR="${NFS_MIRROR:-}"
TK_DIR="${TK_DIR:-}"
PORT="${PORT:-9200}"
SERVED_NAME="${SERVED_NAME:-glm53-mk34}"
DP_SIZE="${DP_SIZE:-4}"

USE_EXISTING_SERVER="${USE_EXISTING_SERVER:-0}"
KEEP_SERVER_ALIVE="${KEEP_SERVER_ALIVE:-0}"
RUN_GSM8K_GATE="${RUN_GSM8K_GATE:-1}"
EVALSCOPE_BIN="${EVALSCOPE_BIN:-evalscope}"
GSM8K_DATASET_PATH="${GSM8K_DATASET_PATH:-}"
EVAL_VENV_BIN="${EVAL_VENV_BIN:-}"
AISBENCH_PYTHONPATH="${AISBENCH_PYTHONPATH:-}"

if [ -z "$TK_DIR" ] || [ ! -f "$TK_DIR/aisbench_test.py" ]; then
  echo "ERROR: TK_DIR containing aisbench_test.py is required. Example: TK_DIR=/path/to/tk_client" >&2
  exit 2
fi
if [ "$USE_EXISTING_SERVER" != "1" ] && [ ! -f "$SERVE_SCRIPT" ]; then
  echo "ERROR: SERVE_SCRIPT not found: $SERVE_SCRIPT" >&2
  exit 2
fi

mkdir -p "$EXP_DIR"
if [ -n "$NFS_MIRROR" ]; then
  mkdir -p "$NFS_MIRROR"
fi

SERVE_LOG="$EXP_DIR/serve.out"
SUMMARY_TSV="$EXP_DIR/summary.tsv"
printf "name\tinput_len\thit\tconcurrency\tdata_num\tstatus\toutput_tps\te2e_tps\tduration_s\tttft_ms\ttpot_ms\titl_ms\tavg_out_len\tfail_cnt\n" > "$SUMMARY_TSV"
if [ -n "$NFS_MIRROR" ]; then
  cp "$SUMMARY_TSV" "$NFS_MIRROR/summary.tsv"
fi

SERVER_PID=""
SERVER_PGID=""
cleanup() {
  echo "=== CLEANUP ($(date '+%F %T')) ==="
  if [ -n "$NFS_MIRROR" ]; then
    cp "$SUMMARY_TSV" "$NFS_MIRROR/summary.tsv" 2>/dev/null || true
    cp "$EXP_DIR/driver.log" "$NFS_MIRROR/driver.log" 2>/dev/null || true
  fi
  if [ "$USE_EXISTING_SERVER" = "1" ]; then
    echo "USE_EXISTING_SERVER=1 -> leaving pre-existing server untouched."
    return
  fi
  if [ "$KEEP_SERVER_ALIVE" = "1" ]; then
    echo "KEEP_SERVER_ALIVE=1 -> keeping self-launched server PID=$SERVER_PID PGID=$SERVER_PGID alive."
    return
  fi
  if [ -n "$SERVER_PGID" ]; then
    echo "Stopping self-launched server process group PGID=$SERVER_PGID..."
    kill -TERM -"$SERVER_PGID" 2>/dev/null || true
    for _ in $(seq 1 15); do
      if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -KILL -"$SERVER_PGID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if [ "$USE_EXISTING_SERVER" = "1" ]; then
  echo "=== VERIFYING EXISTING SERVER ON 127.0.0.1:${PORT} ==="
  if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "ERROR: USE_EXISTING_SERVER=1 but http://127.0.0.1:${PORT}/health is not reachable." >&2
    exit 1
  fi
else
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "ERROR: Port $PORT is already serving a healthy vLLM instance. Stop it or set USE_EXISTING_SERVER=1." >&2
    exit 1
  fi
  rm -f "$SERVE_LOG"
  echo "=== START SERVER VIA $SERVE_SCRIPT ($(date '+%F %T')) ==="
  PORT="$PORT" SERVED_NAME="$SERVED_NAME" DP_SIZE="$DP_SIZE" \
    setsid bash "$SERVE_SCRIPT" > "$SERVE_LOG" 2>&1 < /dev/null &
  SERVER_PID=$!
  SERVER_PGID=$(ps -o pgid= -p "$SERVER_PID" | tr -d ' ')
  echo "Started vllm serve PID=$SERVER_PID PGID=$SERVER_PGID"

  READY=0
  for _ in $(seq 1 720); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null || grep -q "EngineCore failed to start" "$SERVE_LOG" 2>/dev/null; then
      echo "SERVER_EXITED_EARLY"
      tail -n 80 "$SERVE_LOG" || true
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 5
  done
  if [ "$READY" != "1" ]; then
    echo "SERVER_HEALTH_TIMEOUT"
    tail -n 80 "$SERVE_LOG" || true
    exit 1
  fi
  echo "=== SERVER_READY ($(date '+%F %T')) ==="
  grep -E "Enabled device-length|ACL graph replay is active|main=\[|DPEngineCoreProc|Available KV cache memory|NPU KV cache size|overlay\]" "$SERVE_LOG" | head -n 30 || true
fi

echo "=== CURL SANITY CHECK ==="
curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"${SERVED_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 + 25? Answer with just the number.\"}],\"max_tokens\":32,\"temperature\":0.0}" | head -c 500
echo ""

if [ "$RUN_GSM8K_GATE" = "1" ]; then
  if [ -z "$GSM8K_DATASET_PATH" ]; then
    echo "WARN: RUN_GSM8K_GATE=1 but GSM8K_DATASET_PATH is empty; trying default evalscope gsm8k dataset."
    DATASET_ARGS='{"gsm8k": {"subset_list": ["default"], "few_shot_num": 0}}'
  else
    DATASET_ARGS="{\"gsm8k\": {\"local_path\": \"${GSM8K_DATASET_PATH}\", \"subset_list\": [\"default\"], \"few_shot_num\": 0}}"
  fi
  echo "=== EVALSCOPE 100-Q GSM8K GATE ($(date '+%F %T')) ==="
  rm -rf "$EXP_DIR/evalscope_smoke"
  "$EVALSCOPE_BIN" eval \
    --model "$SERVED_NAME" \
    --api-url "http://127.0.0.1:${PORT}/v1" \
    --api-key EMPTY \
    --eval-type openai_api \
    --datasets gsm8k \
    --dataset-args "$DATASET_ARGS" \
    --limit 100 \
    --eval-batch-size 64 \
    --generation-config '{"temperature": 0.0, "max_tokens": 2048}' \
    --work-dir "$EXP_DIR/evalscope_smoke" > "$EXP_DIR/evalscope_smoke.log" 2>&1 || true

  EVAL_PASS=$(python3 - "$EXP_DIR/evalscope_smoke" "$EXP_DIR/evalscope_smoke.log" <<'PY'
import glob, json, re, sys
from pathlib import Path
work_dir, log_file = sys.argv[1], sys.argv[2]
score = None
for p in glob.glob(f"{work_dir}/**/reports/**/*.json", recursive=True):
    try:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if isinstance(data, dict) and "score" in data:
            score = float(data["score"])
            break
    except Exception:
        pass
if score is None and Path(log_file).exists():
    txt = Path(log_file).read_text(encoding="utf-8", errors="replace")
    m = re.findall(r"GSM8K\s*│.*?│\s*([\d.]+)%\s*│", txt)
    if m:
        score = float(m[-1]) / 100.0
print(f"EVALSCOPE_SCORE={score}", file=sys.stderr)
print("PASS" if (score is not None and score >= 0.94) else "FAIL")
PY
)
  echo "EVALSCOPE_GATE=$EVAL_PASS"
  if [ -n "$NFS_MIRROR" ]; then
    cp "$EXP_DIR/evalscope_smoke.log" "$NFS_MIRROR/evalscope_smoke.log" 2>/dev/null || true
  fi
  if [ "$EVAL_PASS" != "PASS" ]; then
    echo "=== EVALSCOPE GATE FAILED, ABORTING BENCHMARK ==="
    tail -n 40 "$EXP_DIR/evalscope_smoke.log" || true
    exit 1
  fi
fi

echo "=== 34-CASE FULL LONG-CONTEXT BENCHMARK (DP=${DP_SIZE}, NO SHORT SEQS) ($(date '+%F %T')) ==="
cd "$TK_DIR"
if [ -n "$EVAL_VENV_BIN" ] && [ -d "$EVAL_VENV_BIN" ]; then
  export PATH="$EVAL_VENV_BIN:$PATH"
fi
if [ -n "$AISBENCH_PYTHONPATH" ]; then
  export PYTHONPATH="$AISBENCH_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
fi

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
    python3 aisbench_test.py --input_len "$in_len" --output_len 1024 --data_num "$dnum" --concurrency "$cc" \
      --test_type stream --dataset_type normal --seed 1028 --dp "$DP_SIZE" --npu_num 1 --repeat 1 > "$log" 2>&1 || rc=$?
  else
    python3 aisbench_test.py --input_len "$in_len" --output_len 1024 --data_num "$dnum" --concurrency "$cc" \
      --test_type stream --dataset_type prefix_cache --prefix_num 1 --repeat_rate "$hit" \
      --prefix_test --seed 1028 --dp "$DP_SIZE" --npu_num 1 --repeat 1 > "$log" 2>&1 || rc=$?
  fi
  local post_lines=0
  if [ -f "$TK_DIR/aisbench_result.csv" ]; then
    post_lines=$(wc -l < "$TK_DIR/aisbench_result.csv")
  fi
  python3 - "$name" "$in_len" "$hit" "$cc" "$dnum" "$rc" "$pre_lines" "$post_lines" "$TK_DIR/aisbench_result.csv" "$log" "$SUMMARY_TSV" <<'PY'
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
  if [ -n "$NFS_MIRROR" ]; then
    cp "$SUMMARY_TSV" "$NFS_MIRROR/summary.tsv" 2>/dev/null || true
  fi
}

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
echo "=== ALL_34_LONG_CASES_DONE ($(date '+%F %T')) ==="
