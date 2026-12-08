#!/usr/bin/env python3
import concurrent.futures
import glob
import json
import re
import time
from pathlib import Path
from openai import OpenAI

EXP_DIR = Path("/workspace/glm53_opt/exp_16die_dp4_tp4_mb16k_p0_gpqa64k/supplement_24_128k")
NFS_MIRROR = Path("/data_work/liangliang/glm53_opt_backup_20261204/results/exp_16die_dp4_tp4_mb16k_p0_gpqa64k/supplement_24_128k")
EXP_DIR.mkdir(parents=True, exist_ok=True)
NFS_MIRROR.mkdir(parents=True, exist_ok=True)

pred_file = sorted(glob.glob("/workspace/glm53_opt/exp_16die_dp4_tp4_mb16k_p0_gpqa64k/evalscope_gpqa64k/**/predictions/**/*.jsonl", recursive=True))[-1]
rev_file = sorted(glob.glob("/workspace/glm53_opt/exp_16die_dp4_tp4_mb16k_p0_gpqa64k/evalscope_gpqa64k/**/reviews/**/*.jsonl", recursive=True))[-1]

preds = [json.loads(l) for l in Path(pred_file).read_text(encoding="utf-8").split("\n") if l.strip()]
revs = [json.loads(l) for l in Path(rev_file).read_text(encoding="utf-8").split("\n") if l.strip()]
assert len(preds) == len(revs) == 198

# Use evalscope's exact MultiChoiceTemplate answer extraction regex
ANSWER_RE = re.compile(r"(?i)ANSWER\s*:\s*[\[\(\*]*([A-D])[\]\)\*]*")

def extract_choice(text: str) -> str:
    if not text:
        return ""
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].upper()
    return ""

tasks = []
non_trunc_correct = 0
non_trunc_total = 0
old_trunc_correct = 0

for pos, (p, r) in enumerate(zip(preds, revs)):
    sc = r.get("sample_score", {}).get("score", {}).get("value", {})
    is_ok = (sc.get("acc", sc.get("accuracy", 0)) == 1) if isinstance(sc, dict) else (sc == 1)
    mo = p.get("model_output", {})
    ch = (mo.get("choices") or [{}])[0]
    stop = ch.get("stop_reason") or ch.get("finish_reason") or ""
    out_tok = mo.get("usage", {}).get("output_tokens", mo.get("usage", {}).get("completion_tokens", 0))
    is_trunc = (stop == "length") or (out_tok >= 65400)
    if is_trunc:
        if is_ok:
            old_trunc_correct += 1
        user_msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"] if m["role"] in ("system", "user")]
        gold = r["target"][0] if isinstance(r["target"], list) else r["target"]
        tasks.append({
            "pos": pos,
            "index": r["index"],
            "gold": str(gold).strip().upper(),
            "old_ok": bool(is_ok),
            "messages": user_msgs,
        })
    else:
        non_trunc_total += 1
        if is_ok:
            non_trunc_correct += 1

print(f"Prepared {len(tasks)} truncated questions (old_trunc_correct={old_trunc_correct}/{len(tasks)}, non_trunc={non_trunc_correct}/{non_trunc_total})", flush=True)
assert len(tasks) == 24, f"Expected 24 tasks, got {len(tasks)}"

client = OpenAI(base_url="http://127.0.0.1:9200/v1", api_key="EMPTY", timeout=3600.0)

def run_one(item):
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model="glm53-mk34",
            messages=item["messages"],
            temperature=0.6,
            top_p=0.95,
            max_tokens=131072,
            seed=42,
        )
        elapsed = time.time() - t0
        choice = resp.choices[0]
        content = choice.message.content or ""
        finish = choice.finish_reason or ""
        out_tok = resp.usage.completion_tokens if resp.usage else 0
        pred = extract_choice(content)
        ok = (pred == item["gold"])
        # Check tight repetition loop in tail
        tail = content[-4000:]
        chunk = tail[-300:-180]
        rep_cnt = tail.count(chunk) if len(chunk) == 120 else 0
        res = {
            "pos": item["pos"],
            "index": item["index"],
            "gold": item["gold"],
            "pred": pred,
            "correct": ok,
            "old_ok": item["old_ok"],
            "finish_reason": finish,
            "output_tokens": out_tok,
            "elapsed_s": round(elapsed, 1),
            "tail_rep_cnt": rep_cnt,
            "error": None,
            "tail_400": content[-400:],
        }
        print(f"DONE idx={item['index']:3d} gold={item['gold']} pred={pred or '-':1s} ok={int(ok)} (old={int(item['old_ok'])}) fin={finish:6s} tok={out_tok:6d} rep={rep_cnt:2d} t={elapsed:6.1f}s", flush=True)
        return res
    except Exception as e:
        elapsed = time.time() - t0
        print(f"ERR  idx={item['index']:3d} err={e} t={elapsed:.1f}s", flush=True)
        return {
            "pos": item["pos"],
            "index": item["index"],
            "gold": item["gold"],
            "pred": "",
            "correct": False,
            "old_ok": item["old_ok"],
            "finish_reason": "error",
            "output_tokens": 0,
            "elapsed_s": round(elapsed, 1),
            "tail_rep_cnt": 0,
            "error": str(e),
            "tail_400": "",
        }

t_all = time.time()
results = []
out_jsonl = EXP_DIR / "results_24_128k.jsonl"
out_jsonl.write_text("", encoding="utf-8")

with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
    futs = [ex.submit(run_one, it) for it in tasks]
    for fut in concurrent.futures.as_completed(futs):
        r = fut.result()
        results.append(r)
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

results.sort(key=lambda x: x["pos"])
new_trunc_correct = sum(1 for r in results if r["correct"])
still_trunc = sum(1 for r in results if r["finish_reason"] == "length" or r["output_tokens"] >= 130900)
finished_128k = [r for r in results if not (r["finish_reason"] == "length" or r["output_tokens"] >= 130900)]
finished_128k_ok = sum(1 for r in finished_128k if r["correct"])
merged_correct = non_trunc_correct + new_trunc_correct
merged_acc = merged_correct / 198.0 * 100.0
summary = {
    "total_questions": 198,
    "non_trunc_64k_total": non_trunc_total,
    "non_trunc_64k_correct": non_trunc_correct,
    "supplement_24_old_64k_correct": old_trunc_correct,
    "supplement_24_new_128k_correct": new_trunc_correct,
    "supplement_24_finished_within_128k": len(finished_128k),
    "supplement_24_finished_within_128k_correct": finished_128k_ok,
    "supplement_24_still_truncated_at_128k": still_trunc,
    "merged_198_correct": merged_correct,
    "merged_198_accuracy_pct": round(merged_acc, 2),
    "non_trunc_total_after_128k": non_trunc_total + len(finished_128k),
    "non_trunc_correct_after_128k": non_trunc_correct + finished_128k_ok,
    "non_trunc_accuracy_after_128k_pct": round((non_trunc_correct + finished_128k_ok) / max(non_trunc_total + len(finished_128k), 1) * 100.0, 2),
    "wall_time_s": round(time.time() - t_all, 1),
}
(EXP_DIR / "summary_24_128k.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
(NFS_MIRROR / "summary_24_128k.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
(NFS_MIRROR / "results_24_128k.jsonl").write_text(out_jsonl.read_text(encoding="utf-8"), encoding="utf-8")
print("=== SUPPLEMENT_24_128K_DONE ===")
print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
