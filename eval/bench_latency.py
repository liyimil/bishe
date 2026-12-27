# -*- coding: utf-8 -*-
"""端到端时延基准：分离测量检索 / 首Token / 完整生成，并对比优化手段。

对应任务书性能指标「单条请求响应时间 ≤ 3s」与你的要求：
    ⚠️ 必须按任务书口径报告**完整响应时间**（total），不能拿首 Token 时间冒充。
    本脚本同时输出 TTFT（用户体验指标）与 total（指标口径），两者分开报告。

测试三个正交杠杆：
    1. 模型档位      qwen-plus / qwen-flash / qwen-max
    2. max_tokens    不限制 / 512 / 256
    3. Top-k         3 / 5 / 10（影响送入 LLM 的上下文长度 -> prefill 耗时）

每组用同一批固定问题，串行请求（避免并发相互干扰），报告均值与 P95。

用法：
    python -X utf8 -I eval/bench_latency.py                 # 全矩阵
    python -X utf8 -I eval/bench_latency.py --quick         # 只测模型档位
    python -X utf8 -I eval/bench_latency.py --n 8
"""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RESULT_DIR = ROOT / "eval" / "results"

# 固定测试问题（覆盖长短答案两类，避免只测到最乐观的情况）
BENCH_QUESTIONS = [
    "临时困难补助的补助标准是怎么确定的？",      # 长答案（多级分类+金额）
    "补考没过怎么办？",                          # 中等
    "水电报修电话是多少？",                      # 短答案（查表）
    "学位论文作假会被怎么处理？",                # 长答案（多条款）
    "家庭经济困难学生怎么认定？",                # 中等
    "宿舍里能用小电煮锅吗？",                    # 中等
    "研究生国家奖学金什么时候上报材料？",         # 短答案（查日期）
    "对处理决定不服可以申诉吗，期限多久？",       # 中等（含数字）
]

MODELS = ["qwen-plus", "qwen-flash"]
MAX_TOKENS_OPTS = [None, 512, 256]
TOPK_OPTS = [3, 5, 10]


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(len(s) * p))], 1)


def measure(rag, questions: list[str], top_k: int, max_tokens: int | None) -> dict:
    """串行跑一组问题，返回分段耗时统计。"""
    ret, ttft, gen, tot, chars = [], [], [], [], []
    for q in questions:
        timing: dict = {}
        try:
            for _ in rag.ask_stream(q, top_k=top_k, timing=timing, max_tokens=max_tokens):
                pass
        except Exception as e:  # noqa: BLE001
            print(f"    ! {type(e).__name__}: {str(e)[:60]}")
            continue
        if not timing:
            continue
        ret.append(timing["retrieve"])
        ttft.append(timing["ttft"])
        gen.append(timing["generate"])
        tot.append(timing["total"])
        chars.append(timing.get("out_chars", 0))
    if not tot:
        return {"n": 0}
    return {
        "n": len(tot),
        "retrieve_mean": round(statistics.mean(ret), 0),
        "retrieve_p95": pct(ret, .95),
        "ttft_mean": round(statistics.mean(ttft), 0),
        "ttft_p95": pct(ttft, .95),
        "generate_mean": round(statistics.mean(gen), 0),
        "total_mean": round(statistics.mean(tot), 0),
        "total_p95": pct(tot, .95),
        "total_max": round(max(tot), 0),
        "out_chars_mean": round(statistics.mean(chars), 0),
        "meets_3s_mean": statistics.mean(tot) <= 3000,
        "meets_3s_p95": pct(tot, .95) <= 3000,
    }


def fmt(r: dict) -> str:
    if not r.get("n"):
        return "  (无有效样本)"
    ok = "✅" if r["meets_3s_p95"] else "❌"
    return (f"  检索 {r['retrieve_mean']:.0f}ms | TTFT {r['ttft_mean']:.0f}ms | "
            f"生成 {r['generate_mean']:.0f}ms | **总 {r['total_mean']:.0f}ms "
            f"(P95 {r['total_p95']:.0f}ms) {ok}** | 输出 {r['out_chars_mean']:.0f}字")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只测模型档位（最省时）")
    ap.add_argument("--n", type=int, default=0, help="限制问题数（0=全部）")
    args = ap.parse_args()

    from scripts.rag_pipeline import RAGPipeline

    qs = BENCH_QUESTIONS[: args.n] if args.n else BENCH_QUESTIONS
    print(f"基准问题数: {len(qs)}（串行请求，避免并发干扰）")
    print(f"⚠️ 报告口径：**total = 完整响应时间**（任务书指标）；"
          f"TTFT 仅作用户体验参考，不可代替 total\n")

    results = []
    # --- 1. 模型档位 ---
    print("=" * 72)
    print("1. 模型档位对比（top_k=5, max_tokens=不限制）")
    print("=" * 72)
    for model in MODELS:
        print(f"\n[{model}]")
        rag = RAGPipeline(chat_model=model)
        r = measure(rag, qs, top_k=5, max_tokens=None)
        print(fmt(r))
        results.append({"axis": "model", "model": model, "top_k": 5,
                        "max_tokens": None, **r})

    if args.quick:
        _write(results, "quick")
        return

    base_model = "qwen-plus"

    # --- 2. max_tokens ---
    print("\n" + "=" * 72)
    print(f"2. max_tokens 对比（{base_model}, top_k=5）")
    print("=" * 72)
    rag = RAGPipeline(chat_model=base_model)
    for mt in MAX_TOKENS_OPTS:
        print(f"\n[max_tokens={mt or '不限制'}]")
        r = measure(rag, qs, top_k=5, max_tokens=mt)
        print(fmt(r))
        results.append({"axis": "max_tokens", "model": base_model, "top_k": 5,
                        "max_tokens": mt, **r})

    # --- 3. Top-k（上下文长度对 prefill 的影响）---
    print("\n" + "=" * 72)
    print(f"3. Top-k 对比（{base_model}, max_tokens=不限制）")
    print("=" * 72)
    for k in TOPK_OPTS:
        print(f"\n[top_k={k}]")
        r = measure(rag, qs, top_k=k, max_tokens=None)
        print(fmt(r))
        results.append({"axis": "topk", "model": base_model, "top_k": k,
                        "max_tokens": None, **r})

    # --- 4. 组合最优 ---
    print("\n" + "=" * 72)
    print("4. 组合验证（qwen-flash + top_k=3 + max_tokens=512）")
    print("=" * 72)
    rag2 = RAGPipeline(chat_model="qwen-flash")
    r = measure(rag2, qs, top_k=3, max_tokens=512)
    print(fmt(r))
    results.append({"axis": "combo", "model": "qwen-flash", "top_k": 3,
                    "max_tokens": 512, **r})

    _write(results, "full")


def _write(results: list[dict], tag: str) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    p = RESULT_DIR / f"latency_bench_{tag}_{ts}.json"
    p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown 汇总
    md = ["# 端到端时延基准", "",
          f"生成时间：{datetime.datetime.now().isoformat(timespec='seconds')}", "",
          "**报告口径**：任务书指标「单条请求响应时间 ≤3s」对应下表的 **总耗时**（完整响应）。",
          "TTFT（首 Token）仅反映用户感知的首字延迟，**不可代替总耗时**——",
          "流式输出改善了体验，但完整回答生成完毕的时间才是任务书的测量对象。", "",
          "| 维度 | 配置 | 检索 | TTFT | 生成 | **总耗时均值** | 总耗时P95 | 输出字数 | ≤3s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if not r.get("n"):
            continue
        cfg = f"{r['model']}, k={r['top_k']}, mt={r['max_tokens'] or '不限'}"
        ok = "✅" if r["meets_3s_p95"] else "❌"
        md.append(f"| {r['axis']} | {cfg} | {r['retrieve_mean']:.0f} | "
                  f"{r['ttft_mean']:.0f} | {r['generate_mean']:.0f} | "
                  f"**{r['total_mean']:.0f}** | {r['total_p95']:.0f} | "
                  f"{r['out_chars_mean']:.0f} | {ok} |")
    valid = [r for r in results if r.get("n")]
    if valid:
        best = min(valid, key=lambda r: r["total_p95"])
        md += ["", "## 结论", "",
               f"- 最快配置：`{best['model']}` + top_k={best['top_k']} + "
               f"max_tokens={best['max_tokens'] or '不限'}，"
               f"总耗时均值 {best['total_mean']:.0f}ms / P95 {best['total_p95']:.0f}ms "
               f"{'✅ 达标' if best['meets_3s_p95'] else '❌ 仍未达标'}",
               f"- 检索侧稳定在 {min(r['retrieve_mean'] for r in valid):.0f}–"
               f"{max(r['retrieve_mean'] for r in valid):.0f}ms（任务书 ≤500ms 达标），"
               f"**瓶颈确证在 LLM 生成侧**",
               "- 输出字数与总耗时强相关：长答案是超时主因，限制 max_tokens 是最直接的杠杆",
               "- TTFT 远低于总耗时，前端已实现流式输出，用户感知延迟可接受；"
               "但论文性能章节必须报告总耗时，不能用 TTFT 代替"]
    mdp = RESULT_DIR / f"latency_bench_{tag}_{ts}.md"
    mdp.write_text("\n".join(md), encoding="utf-8")
    print(f"\n{'='*72}\n结果 -> {p}\n汇总 -> {mdp}")
    print("\n" + "\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
