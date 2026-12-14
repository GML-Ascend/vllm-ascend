#!/usr/bin/env python3
"""GPQA-Diamond 64K 截断题 128K 自适应补测脚本（动态题量，无硬编码依赖）。"""
import argparse
import concurrent.futures
import glob
import json
import re
import time
from pathlib import Path

# Match evalscope's MultiChoiceTemplate answer extraction regex
ANSWER_RE = re.compile(r"(?i)ANSWER\s*:\s*[\[\(\*]*([A-D])[\]\)\*]*")


def extract_choice(text: str) -> str:
    """Extract final A/B/C/D answer choice from model output."""
    if not text:
        return ""
    matches = ANSWER_RE.findall(text)
    return matches[-1].upper() if matches else ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-evaluate truncated GPQA-Diamond questions with larger max_tokens."
    )
    parser.add_argument(
        "--evalscope-dir",
        type=Path,
        default=Path("./evalscope_gpqa64k"),
        help="evalscope work_dir containing predictions/ and reviews/ jsonl files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./supplement_128k"),
        help="Output directory for results_128k.jsonl and summary_128k.json.",
    )
    parser.add_argument(
        "--nfs-mirror",
        type=Path,
        default=None,
        help="Optional NFS mirror directory for backup outputs.",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:9200/v1",
        help="OpenAI-compatible vLLM base URL.",
    )
    parser.add_argument(
        "--model",
        default="glm53-mk34",
        help="Served model name.",
    )
    parser.add_argument("--max-tokens", type=int, default=131072)
    parser.add_argument(
        "--trunc-threshold",
        type=int,
        default=65400,
        help="Token threshold treated as truncated in initial 64K run.",
    )
    parser.add_argument("--max-workers", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_eval_pairs(evalscope_dir: Path) -> tuple[list[dict], list[dict]]:
    pred_files = sorted(glob.glob(str(evalscope_dir / "**/predictions/**/*.jsonl"), recursive=True))
    rev_files = sorted(glob.glob(str(evalscope_dir / "**/reviews/**/*.jsonl"), recursive=True))
    if not pred_files or not rev_files:
        raise FileNotFoundError(f"Could not find predictions/reviews jsonl under {evalscope_dir}")
    preds = [json.loads(l) for l in Path(pred_files[-1]).read_text(encoding="utf-8").split("\n") if l.strip()]
    revs = [json.loads(l) for l in Path(rev_files[-1]).read_text(encoding="utf-8").split("\n") if l.strip()]
    if len(preds) != len(revs) or not preds:
        raise ValueError(f"Mismatched or empty predictions ({len(preds)}) vs reviews ({len(revs)})")
    return preds, revs


def run_supplement(args: argparse.Namespace) -> dict:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.nfs_mirror is not None:
        args.nfs_mirror.mkdir(parents=True, exist_ok=True)

    preds, revs = load_eval_pairs(args.evalscope_dir)
    total_questions = len(preds)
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
        is_trunc = (stop == "length") or (out_tok >= args.trunc_threshold)
        if is_trunc:
            if is_ok:
                old_trunc_correct += 1
            user_msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"] if m["role"] in ("system", "user")]
            gold = r["target"][0] if isinstance(r["target"], list) else r["target"]
            tasks.append({
                "pos": pos,
                "index": r.get("index", pos),
                "gold": str(gold).strip().upper(),
                "old_ok": bool(is_ok),
                "messages": user_msgs,
            })
        else:
            non_trunc_total += 1
            if is_ok:
                non_trunc_correct += 1

    print(
        f"Prepared {len(tasks)}/{total_questions} truncated questions "
        f"(old_trunc_correct={old_trunc_correct}/{len(tasks)}, non_trunc={non_trunc_correct}/{non_trunc_total})",
        flush=True,
    )

    out_jsonl = args.out_dir / "results_128k.jsonl"
    out_jsonl.write_text("", encoding="utf-8")
    results = []
    t_all = time.time()

    if tasks:
        from openai import OpenAI

        client = OpenAI(base_url=args.api_url, api_key="EMPTY", timeout=3600.0)
        still_tok_limit = max(args.max_tokens - 172, 1)

        def run_one(item: dict) -> dict:
            t0 = time.time()
            try:
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=item["messages"],
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    seed=args.seed,
                )
                elapsed = time.time() - t0
                choice = resp.choices[0]
                content = choice.message.content or ""
                finish = choice.finish_reason or ""
                out_tok = resp.usage.completion_tokens if resp.usage else 0
                pred = extract_choice(content)
                ok = pred == item["gold"]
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
                print(
                    f"DONE idx={item['index']:3d} gold={item['gold']} pred={pred or '-':1s} "
                    f"ok={int(ok)} (old={int(item['old_ok'])}) fin={finish:6s} tok={out_tok:6d} rep={rep_cnt:2d} t={elapsed:6.1f}s",
                    flush=True,
                )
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

        workers = max(1, min(args.max_workers, len(tasks)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(run_one, it) for it in tasks]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                results.append(r)
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        results.sort(key=lambda x: x["pos"])
        still_trunc = sum(1 for r in results if r["finish_reason"] == "length" or r["output_tokens"] >= still_tok_limit)
        finished_128k = [r for r in results if not (r["finish_reason"] == "length" or r["output_tokens"] >= still_tok_limit)]
    else:
        still_trunc = 0
        finished_128k = []

    fixed_64k_correct = non_trunc_correct + old_trunc_correct
    new_trunc_correct = sum(1 for r in results if r["correct"])
    finished_128k_ok = sum(1 for r in finished_128k if r["correct"])
    merged_correct = non_trunc_correct + new_trunc_correct
    non_trunc_after = non_trunc_total + len(finished_128k)
    non_trunc_ok_after = non_trunc_correct + finished_128k_ok

    summary = {
        "total_questions": total_questions,
        "fixed_64k_correct": fixed_64k_correct,
        "fixed_64k_accuracy_pct": round(fixed_64k_correct / total_questions * 100.0, 2),
        "truncated_count": len(tasks),
        "non_trunc_64k_total": non_trunc_total,
        "non_trunc_64k_correct": non_trunc_correct,
        "supplement_old_64k_correct": old_trunc_correct,
        "supplement_new_128k_correct": new_trunc_correct,
        "supplement_finished_within_128k": len(finished_128k),
        "supplement_finished_within_128k_correct": finished_128k_ok,
        "supplement_still_truncated_at_128k": still_trunc,
        "merged_correct": merged_correct,
        "merged_accuracy_pct": round(merged_correct / total_questions * 100.0, 2),
        "non_trunc_total_after_128k": non_trunc_after,
        "non_trunc_correct_after_128k": non_trunc_ok_after,
        "non_trunc_accuracy_after_128k_pct": round(non_trunc_ok_after / max(non_trunc_after, 1) * 100.0, 2),
        "wall_time_s": round(time.time() - t_all, 1),
    }
    (args.out_dir / "summary_128k.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.nfs_mirror is not None:
        (args.nfs_mirror / "summary_128k.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.nfs_mirror / "results_128k.jsonl").write_text(out_jsonl.read_text(encoding="utf-8"), encoding="utf-8")
    print("=== SUPPLEMENT_128K_DONE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    run_supplement(parse_args())
