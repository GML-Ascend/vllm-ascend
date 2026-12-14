#!/usr/bin/env bash
# GPQA-Diamond 64K 全量评测 + 可选无缝 128K 截断题补测脚本（无全局 pkill，全参数化）
# 用法示例：
#   复用已启动服务跑 64K + 自动 128K 补测：
#     USE_EXISTING_SERVER=1 RUN_SUPPLEMENT_128K=1 GPQA_DATASET_DIR=/path/to/gpqa_diamond_only bash ...
#   自拉起服务并保留在线：
#     MODEL_PATH=/path/to/GLM-5.3-Flash-w8a8 KEEP_SERVER_ALIVE=1 RUN_SUPPLEMENT_128K=1 bash ...
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVE_SCRIPT="${SERVE_SCRIPT:-$SCRIPT_DIR/serve_16die_dp4_tp4_p0.sh}"
SUPP_SCRIPT="${SUPP_SCRIPT:-$SCRIPT_DIR/run_gpqa_24_128k.py}"

EXP_DIR="${EXP_DIR:-./exp_16die_dp4_tp4_mb16k_p0_gpqa64k}"
NFS_MIRROR="${NFS_MIRROR:-}"
PORT="${PORT:-9200}"
SERVED_NAME="${SERVED_NAME:-glm53-mk34}"
EVALSCOPE_BIN="${EVALSCOPE_BIN:-evalscope}"
GPQA_DATASET_DIR="${GPQA_DATASET_DIR:-}"

USE_EXISTING_SERVER="${USE_EXISTING_SERVER:-0}"
KEEP_SERVER_ALIVE="${KEEP_SERVER_ALIVE:-0}"
RUN_SUPPLEMENT_128K="${RUN_SUPPLEMENT_128K:-0}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
SEED="${SEED:-42}"

if [ "$USE_EXISTING_SERVER" != "1" ] && [ ! -f "$SERVE_SCRIPT" ]; then
  echo "ERROR: SERVE_SCRIPT not found: $SERVE_SCRIPT" >&2
  exit 2
fi
if [ "$RUN_SUPPLEMENT_128K" = "1" ] && [ ! -f "$SUPP_SCRIPT" ]; then
  echo "ERROR: SUPP_SCRIPT not found: $SUPP_SCRIPT" >&2
  exit 2
fi

mkdir -p "$EXP_DIR"
if [ -n "$NFS_MIRROR" ]; then
  mkdir -p "$NFS_MIRROR"
fi

SERVE_LOG="$EXP_DIR/serve.out"
SERVER_PID=""
SERVER_PGID=""
cleanup() {
  echo "=== CLEANUP ($(date '+%F %T')) ==="
  if [ -n "$NFS_MIRROR" ]; then
    cp -a "$EXP_DIR/evalscope_gpqa64k.log" "$NFS_MIRROR/" 2>/dev/null || true
    cp -a "$EXP_DIR/driver.log" "$NFS_MIRROR/" 2>/dev/null || true
    find "$EXP_DIR/evalscope_gpqa64k" -name "gpqa_diamond.json" -exec cp -a {} "$NFS_MIRROR/" \; 2>/dev/null || true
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
  echo "=== START SERVER FOR GPQA-DIAMOND 64K VIA $SERVE_SCRIPT ($(date '+%F %T')) ==="
  PORT="$PORT" SERVED_NAME="$SERVED_NAME" \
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
fi

if [ -n "$GPQA_DATASET_DIR" ]; then
  GPQA_DATASET_ARGS="{\"gpqa_diamond\": {\"dataset_id\": \"${GPQA_DATASET_DIR}\"}}"
else
  GPQA_DATASET_ARGS='{}'
fi

echo "=== EVALSCOPE GPQA-DIAMOND (max_tokens=65536, temp=0.6, top_p=0.95, seed=${SEED}) ($(date '+%F %T')) ==="
rm -rf "$EXP_DIR/evalscope_gpqa64k"
"$EVALSCOPE_BIN" eval \
  --model "$SERVED_NAME" \
  --api-url "http://127.0.0.1:${PORT}/v1" \
  --api-key EMPTY \
  --eval-type openai_api \
  --datasets gpqa_diamond \
  --dataset-args "$GPQA_DATASET_ARGS" \
  --eval-batch-size "$EVAL_BATCH_SIZE" \
  --seed "$SEED" \
  --generation-config '{"temperature": 0.6, "top_p": 0.95, "max_tokens": 65536, "timeout": 3600}' \
  --work-dir "$EXP_DIR/evalscope_gpqa64k" > "$EXP_DIR/evalscope_gpqa64k.log" 2>&1

echo "=== GPQA64K_EVAL_DONE ($(date '+%F %T')) ==="
tail -n 35 "$EXP_DIR/evalscope_gpqa64k.log" || true

if [ "$RUN_SUPPLEMENT_128K" = "1" ]; then
  echo "=== SEAMLESS 128K SUPPLEMENT ON SAME ONLINE SERVER ($(date '+%F %T')) ==="
  SUPP_CMD=(
    python3 "$SUPP_SCRIPT"
    --evalscope-dir "$EXP_DIR/evalscope_gpqa64k"
    --out-dir "$EXP_DIR/supplement_128k"
    --api-url "http://127.0.0.1:${PORT}/v1"
    --model "$SERVED_NAME"
    --seed "$SEED"
  )
  if [ -n "$NFS_MIRROR" ]; then
    SUPP_CMD+=(--nfs-mirror "$NFS_MIRROR/supplement_128k")
  fi
  "${SUPP_CMD[@]}"
fi
