#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import re
import time
import urllib.request
from pathlib import Path

GSM8K_PATH = "/workspace/ops-transformer-cann91/.run_c91/tk_client/GSM8K.jsonl"
URL = "http://127.0.0.1:9200/v1/chat/completions"
MODEL = "glm53-mk34"

PROMPTS = [
    "请详细推导等差数列与等比数列前n项和公式，并给出三个竞赛级应用例题与完整解答。",
    "Write a complete Python implementation of a thread-safe LRU cache with TTL expiration and unit tests.",
    "请从硬件微架构角度详细分析矩阵乘与向量归约在流水线并行中的带宽瓶颈与优化策略。",
    "Explain the mathematical formulation of speculative decoding, rejection sampling, and block verification in detail.",
    "写一篇关于分布式推理系统中 Prefill-Decode 分离与 KV Cache 压缩技术的深度技术综述。",
    "Solve step by step: Find all integer solutions (x, y) to x^2 - 2y^2 = 1 with 1 <= x <= 1000, and prove why.",
    "请设计一个支持动态扩缩容的分布式 KV 存储系统架构，详细说明一致性哈希、副本同步与故障恢复流程。",
    "Write a C++20 lock-free MPMC ring buffer with memory_order annotations and explain why each ordering is sufficient.",
]


def call_chat(prompt: str, max_tokens: int, seed: int, temperature: float, top_p: float):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    txt = data["choices"][0]["message"].get("content") or ""
    toks = int(data.get("usage", {}).get("completion_tokens", 0))
    return txt, toks, dt


def run_throughput(cc: int, total_n: int, max_tokens: int, temperature: float, top_p: float):
    t0 = time.perf_counter()
    toks_sum = 0
    errors = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=cc) as ex:
        futs = [
            ex.submit(call_chat, PROMPTS[i % len(PROMPTS)], max_tokens, 1028 + i, temperature, top_p)
            for i in range(total_n)
        ]
        for fut in concurrent.futures.as_completed(futs):
            try:
                _, toks, _ = fut.result()
                toks_sum += toks
            except Exception as e:
                errors += 1
                print(f"[sampling err c={cc}] {e}", flush=True)
    dur = time.perf_counter() - t0
    tps = toks_sum / dur if dur > 0 else 0.0
    print(f"SAMPLING_TP c={cc} N={total_n} temp={temperature} top_p={top_p}: output_tps={tps:.2f} total_toks={toks_sum} dur={dur:.2f}s errors={errors}", flush=True)
    return tps, toks_sum, dur, errors


def extract_num(text: str):
    m_hash = re.findall(r"####\s*([+-]?\$?[\d,]+(?:\.\d+)?)", text)
    s = m_hash[-1] if m_hash else None
    if s is None:
        m_box = re.findall(r"\\boxed\{([^}]+)\}", text)
        s = m_box[-1] if m_box else None
    if s is None:
        m_nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
        s = m_nums[-1] if m_nums else None
    if not s:
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s.replace(",", "").replace("$", "").rstrip("."))
    return float(m.group(0)) if m else None


def run_gsm8k(limit: int, temperature: float, top_p: float):
    items = [json.loads(line) for line in Path(GSM8K_PATH).read_text(encoding="utf-8").splitlines() if line.strip()][:limit]
    correct = 0
    errors = 0
    toks_sum = 0
    t0 = time.perf_counter()

    def one(idx, item):
        prompt = f"Solve the following math problem step by step. Put your final numeric answer after #### at the end of your response.\n\nQuestion: {item['question']}"
        txt, toks, _ = call_chat(prompt, 2048, 1028 + idx, temperature, top_p)
        pred = extract_num(txt)
        gold = extract_num(item["answer"])
        ok = (pred is not None and gold is not None and abs(pred - gold) < 1e-4)
        return ok, toks

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as ex:
        for ok, toks in ex.map(lambda p: one(*p), enumerate(items)):
            toks_sum += toks
            if ok:
                correct += 1
    dur = time.perf_counter() - t0
    print(f"SAMPLING_GSM8K limit={limit} temp={temperature} top_p={top_p}: acc={correct}/{limit} ({correct/limit*100:.1f}%) toks={toks_sum} dur={dur:.2f}s errors={errors}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--gsm8k", type=int, default=50)
    args = ap.parse_args()
    run_gsm8k(args.gsm8k, args.temp, args.top_p)
    run_throughput(16, 32, 512, args.temp, args.top_p)
    run_throughput(32, 64, 512, args.temp, args.top_p)
