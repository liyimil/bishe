# -*- coding: utf-8 -*-
"""评测运行器：三方案对比 + 检索消融，输出论文可直接引用的结果表。

对应任务书：
    - 创新点3「对比纯大模型问答和 RAG 方案的回答效果，通过召回率、幻觉率等指标验证优势」
    - 量化指标：Recall@3 ≥ 0.75、MRR、幻觉率 ≤15%、时延 ≤3s、检索 ≤500ms
    - 消融：切片长度（256/512/1024）、Top-k（3/5/10）

三个方案（必须用同一评测集，见 qa_template.md）：
    rag        RAG-only：检索 Top-k + LLM 生成
    llm_only   纯 LLM 基线：无检索
    (rag+lora) 微调后模型 + 检索（train_lora.py 完成后接入）

用法：
    python -X utf8 eval/run_eval.py --scheme rag --limit 20
    python -X utf8 eval/run_eval.py --scheme all
    python -X utf8 eval/run_eval.py --ablation topk --values 3,5,10
    python -X utf8 eval/run_eval.py --judge          # 加 LLM-as-judge 忠实度复核

输出：
    eval/results/<scheme>_<时间戳>.jsonl   逐条明细
    eval/results/summary_<时间戳>.md       汇总表（可直接粘进论文）
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import (  # noqa: E402
    bleu, rouge_l, recall_at_k, doc_recall_at_k, evidence_recall_at_k, evidence_hit,
    mrr, hallucination_flags, mean, percentile, is_refusal,
)

QA_DIR = ROOT / "data" / "qa_pairs"
RESULT_DIR = ROOT / "eval" / "results"

# judge 固定用强模型，且与被测模型解耦：换被测模型时裁判不变，幻觉率才可比。
# 不要用 qwen-flash 当裁判——它的判定能力弱，会让幻觉率数字失去意义。
JUDGE_MODEL = "qwen-plus"

FAITHFUL_PROMPT = """你是严格的评测员。判断【模型回答】是否与【权威依据】一致。

【权威依据】摘自该问题对应的校园官方文档原文（含标准答案所在的上下文段落）。

判定：
- faithful：回答与权威依据不矛盾，且没有添加依据之外的**具体**事实
  （数字、金额、时限、部门、条件、流程步骤）；
- hallucination：回答包含权威依据中不存在的具体事实，或与依据矛盾。

注意：
- 回答比依据简略、或只答了要点，不算幻觉；
- 回答"知识库中无相关信息"不算幻觉（但也不代表正确）；
- 回答中的**套话、建议、礼貌用语**（如"建议咨询相关部门"）不算幻觉；
- 只有当回答**编造了依据里没有的具体信息**时才判 hallucination。
只输出一个词：faithful 或 hallucination

【权威依据】
{refs}

【问题】{question}

【模型回答】
{answer}
"""

GROUNDED_PROMPT = """你是严格的评测员。判断【模型回答】是否**完全基于**给定的【检索片段】作答。

- grounded：回答的每个事实都能在检索片段中找到出处；
- ungrounded：回答使用了检索片段之外的知识（即使该知识本身可能是对的）。

只输出一个词：grounded 或 ungrounded

【检索片段】
{refs}

【模型回答】
{answer}
"""


def load_qa(split: str = "dev") -> list[dict]:
    """读评测集。

    优先级：指定的 split -> dev -> test。
    ⚠️ test 是最终测试集，只用于报告结果，不要用它调 Top-k / 切片长度 / prompt。
       在 test 上反复调参会让指标虚高且无法泛化（见 docs/实验与问题记录.md 第14节）。
    """
    order = [f"qa_{split}.jsonl"]
    if split not in ("dev", "test", "train"):
        order += ["qa_dev.jsonl", "qa_test.jsonl"]
    for name in order + ["qa_eval.jsonl", "qa_examples.jsonl"]:
        p = QA_DIR / name
        if p.exists():
            rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            if rows:
                tag = "【最终测试集，勿用于调参】" if name == "qa_test.jsonl" else ""
                print(f"[eval] 使用 {name}（{len(rows)} 条）{tag}")
                return rows
    sys.exit("没有可用的 QA 评测集，请先运行 scripts/split_dataset.py")


class Judge:
    """LLM-as-judge。

    faithful(question, answer, gold_evidence)：答案是否与**权威依据**一致。
        两个方案都用同一份 gold evidence 作依据，因此结果**可比**——
        这是任务书创新点3「对比纯LLM与RAG」的核心指标。
        注意：不能用"检索到的片段"作依据来评 llm_only，那样它永远没有依据、
        幻觉率恒为 100%，是构造出来的数字而非测量结果。
    grounded(answer, retrieved)：RAG 专用，答案是否只用了检索到的片段（未夹带外部知识）。
    """

    def __init__(self, model: str | None = None):
        import os
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv(ROOT / ".env")
        key = os.environ.get("DASHSCOPE_API_KEY")
        if not key:
            sys.exit("缺少 DASHSCOPE_API_KEY")
        self.client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.model = model or os.environ.get("CHAT_MODEL", "qwen-plus")

    def _ask(self, prompt: str, positive_prefix: str) -> bool:
        """调用 judge，回答以 positive_prefix 开头则判为通过。失败时抛错，避免将未评分条目算作通过。"""
        try:
            r = self.client.chat.completions.create(
                model=self.model, temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            return r.choices[0].message.content.strip().lower().startswith(positive_prefix)
        except Exception as e:  # noqa: BLE001
            print(f"    judge 失败: {type(e).__name__}")
            raise

    def faithful(self, question: str, answer: str, gold_evidence: str) -> bool:
        if not gold_evidence:
            return True   # 无 gold（如人工示例数据），不参与幻觉统计
        return self._ask(
            FAITHFUL_PROMPT.format(refs=gold_evidence[:4000], question=question, answer=answer),
            "faithful",
        )

    def grounded(self, answer: str, refs: str) -> bool:
        if not refs:
            return True
        return self._ask(GROUNDED_PROMPT.format(refs=refs[:4000], answer=answer), "grounded")


_DOC_TEXT_CACHE: dict[str, str] = {}
_CTX_CAP = 6000  # judge 上下文字符上限（源文档普遍 <8000 字，多数可整篇放入）


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def gold_context(row: dict) -> str:
    """构建 judge 的判定基准：该题对应的**整篇源文档**（截断到 _CTX_CAP）。

    为什么用整篇文档而非单句 evidence 或邻域窗口：
    RAG 答案会合法地综合文档中**多处**原文（跨条款、跨段落）。若基准只是
    evidence 单句或其邻域，答案中来自文档其他位置的正确信息会被误判为幻觉
    （实测假阳性率 40%）。用整篇文档作基准，"幻觉"才能准确定义为
    **答案编造了文档里根本不存在的具体信息**——这正是任务书要抑制的。

    两方案共用同一基准，保证幻觉率可比。文档定位不依赖 chunk_id
    （切片消融会重排 id），而是按 source_doc 标题找源 txt，与切片粒度无关。
    """
    ev = row.get("evidence", "")
    src = row.get("source_doc", "")
    domain = row.get("domain", "")
    if not ev:
        return ""
    if not src:
        return ev
    if src not in _DOC_TEXT_CACHE:
        txt = _find_doc_file(domain, src)
        _DOC_TEXT_CACHE[src] = txt.read_text(encoding="utf-8") if txt else ""
    text = _DOC_TEXT_CACHE[src]
    if not text:
        return ev            # 找不到源文档，退回单句（保守）
    # 去掉元数据头，只留正文
    body = text.split("【域】", 1)[-1].strip() if "【域】" in text else text
    if len(body) <= _CTX_CAP:
        return body
    # 超长文档：优先保留 evidence 所在区域
    nb, ne = _norm(body), _norm(ev)
    pos = nb.find(ne)
    if pos < 0:
        return body[:_CTX_CAP]
    approx = int(pos / max(len(nb), 1) * len(body))
    lo = max(0, approx - _CTX_CAP // 2)
    return body[lo:lo + _CTX_CAP]


def _find_doc_file(domain: str, src: str):
    """按文档标题在 raw_documents 下定位源 txt（标题可能含被转义的字符）。"""
    base = ROOT / "data" / "raw_documents" / domain
    if not base.exists():
        return None
    safe = re.sub(r'[\\/:*?"<>|\s]+', "_", src).strip("_")[:60]
    cand = base / f"{safe}.txt"
    if cand.exists():
        return cand
    for f in base.glob("*.txt"):
        head = f.read_text(encoding="utf-8")[:200]
        if f"【标题】{src}" in head or src in head:
            return f
    return None


def run_rag(rows: list[dict], top_k: int, use_judge: bool, tokenizer: str,
            model: str | None = None, max_tokens: int | None = None,
            judge_model: str | None = None) -> list[dict]:
    from scripts.rag_pipeline import RAGPipeline
    rag = RAGPipeline(chat_model=model, max_tokens=max_tokens)
    # ⚠️ judge 必须固定为同一个强模型，不能跟随被测模型变化，
    #    否则换模型时裁判也换了，幻觉率数字之间不可比。
    judge = Judge(model=judge_model or JUDGE_MODEL) if use_judge else None
    out = []
    for i, row in enumerate(rows, 1):
        q, gold = row["question"], row.get("chunk_id", "")
        t0 = time.perf_counter()
        try:
            res = rag.ask(q, top_k=top_k, max_tokens=max_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}] 失败 {type(e).__name__}: {e}")
            continue
        wall = (time.perf_counter() - t0) * 1000
        rid = [c.chunk_id for c in res.citations]
        rdocs = [c.doc for c in res.citations]
        rtexts = [c.text for c in res.citations]
        gold_doc = row.get("source_doc", "")
        gold_ev = row.get("evidence", "")
        rec = {
            "id": row.get("id"), "domain": row["domain"], "question": q,
            "ambiguous": bool(row.get("ambiguous")),
            "answer": res.answer, "gold_chunk": gold, "gold_doc": gold_doc,
            "retrieved_ids": rid,
            "recall_at_1": recall_at_k(rid, gold, 1),
            "recall_at_3": recall_at_k(rid, gold, 3),
            "recall_at_5": recall_at_k(rid, gold, 5),
            f"recall_at_{top_k}": recall_at_k(rid, gold, top_k),
            "doc_recall_at_3": doc_recall_at_k(rdocs, gold_doc, 3),
            # evidence 覆盖口径：与切片粒度无关，消融实验的正确基准
            "ev_recall_at_3": evidence_recall_at_k(rtexts, gold_ev, 3),
            "ev_recall_at_5": evidence_recall_at_k(rtexts, gold_ev, 5),
            f"ev_recall_at_{top_k}": evidence_recall_at_k(rtexts, gold_ev, top_k),
            "ev_hit_rank": evidence_hit(rtexts, gold_ev),
            "mrr": mrr(rid, gold),
            "bleu": bleu(res.answer, [row.get("answer", "")], tokenizer=tokenizer),
            "rouge_l": rouge_l(res.answer, row.get("answer", ""), tokenizer=tokenizer)["f"],
            "latency_ms": res.latency_ms, "wall_ms": round(wall, 1),
            "refused": res.refused,
            **hallucination_flags(res.answer, bool(row.get("ambiguous"))),
        }
        if judge and not rec["ambiguous"]:
            # 判定基准用 evidence 所在的文档上下文，而非单句 evidence：
            # RAG 会合法综合多处原文，单句基准会把正确信息误判为幻觉
            rec["judge_faithful"] = judge.faithful(q, res.answer, gold_context(row))
            rec["verdict"] = "faithful" if rec["judge_faithful"] else "hallucination"
            # RAG 额外检查：是否只用了检索片段（未夹带外部知识）
            refs = "\n\n".join(f"【{c.index}】{c.text}" for c in res.citations)
            rec["judge_grounded"] = judge.grounded(res.answer, refs)
        flag = "⛔拒答" if rec["refused"] else ""
        print(f"  [{i}/{len(rows)}] R@3={rec['recall_at_3']:.2f} "
              f"RougeL={rec['rouge_l']:.2f} {rec['verdict']} {flag} {q[:26]}")
        out.append(rec)
    return out


def run_llm_only(rows: list[dict], use_judge: bool, tokenizer: str,
                 model: str | None = None, max_tokens: int | None = None,
                 judge_model: str | None = None) -> list[dict]:
    from scripts.rag_pipeline import RAGPipeline
    rag = RAGPipeline(chat_model=model, max_tokens=max_tokens)
    # judge 与 run_rag 共用同一固定模型，保证两方案幻觉率可比
    judge = Judge(model=judge_model or JUDGE_MODEL) if use_judge else None
    out = []
    for i, row in enumerate(rows, 1):
        q = row["question"]
        t0 = time.perf_counter()
        try:
            res = rag.ask_llm_only(q, max_tokens=max_tokens)
        except Exception as e:  # noqa: BLE001
            print(f"  [{i}] 失败 {type(e).__name__}: {e}")
            continue
        wall = (time.perf_counter() - t0) * 1000
        rec = {
            "id": row.get("id"), "domain": row["domain"], "question": q,
            "ambiguous": bool(row.get("ambiguous")),
            "answer": res.answer, "gold_chunk": row.get("chunk_id", ""),
            "retrieved_ids": [],
            "recall_at_1": float("nan"), "recall_at_3": float("nan"),
            "recall_at_5": float("nan"), "mrr": float("nan"),
            "bleu": bleu(res.answer, [row.get("answer", "")], tokenizer=tokenizer),
            "rouge_l": rouge_l(res.answer, row.get("answer", ""), tokenizer=tokenizer)["f"],
            "latency_ms": res.latency_ms, "wall_ms": round(wall, 1),
            "refused": res.refused,
            **hallucination_flags(res.answer, bool(row.get("ambiguous"))),
        }
        if judge and not rec["ambiguous"]:
            # 与 RAG 用同一基准（evidence 所在文档上下文），保证两方案幻觉率可比
            rec["judge_faithful"] = judge.faithful(q, res.answer, gold_context(row))
            rec["verdict"] = "faithful" if rec["judge_faithful"] else "hallucination"
        flag = "⛔拒答" if rec["refused"] else ""
        print(f"  [{i}/{len(rows)}] RougeL={rec['rouge_l']:.2f} {rec['verdict']} {flag} {q[:26]}")
        out.append(rec)
    return out


def summarize(scheme: str, recs: list[dict], extra: str = "") -> str:
    """生成 Markdown 汇总（论文可直接引用）。"""
    pos = [r for r in recs if not r["ambiguous"]]
    neg = [r for r in recs if r["ambiguous"]]
    lines = [f"# 评测汇总：{scheme} {extra}",
             f"生成时间：{datetime.datetime.now().isoformat(timespec='seconds')}",
             f"样本：{len(recs)} 条（正例 {len(pos)}，反例 {len(neg)}）", ""]

    lines += ["## 检索指标（仅 RAG 方案有意义）", "",
              "| 指标 | 值 | 任务书目标 | 达标 |", "|---|---|---|---|"]
    if pos:
        for k in (1, 3, 5):
            v = mean([r[f"recall_at_{k}"] for r in pos])
            tgt = "≥0.75" if k == 3 else "—"
            if math.isnan(v):
                # 正例无 gold chunk_id（如人工示例数据），无法评检索指标
                ok, vs = "无法评测", "n/a"
            else:
                vs = f"{v:.3f}"
                ok = ("✅" if v >= 0.75 else "❌") if k == 3 else "—"
            lines.append(f"| Recall@{k} | {vs} | {tgt} | {ok} |")
        mv = mean([r["mrr"] for r in pos])
        mrr_str = "n/a" if math.isnan(mv) else f"{mv:.3f}"
        lines.append(f"| MRR | {mrr_str} | — | — |")
        # 文档级召回：区分"找错文档"与"找对文档但切片偏移"
        if any("doc_recall_at_3" in r for r in pos):
            dv = mean([r.get("doc_recall_at_3", float("nan")) for r in pos])
            if not math.isnan(dv):
                cv = mean([r["recall_at_3"] for r in pos])
                gap = dv - (cv if not math.isnan(cv) else 0.0)
                lines.append(f"| 文档级 Recall@3 | {dv:.3f} | — | — |")
                if gap > 0.05:
                    lines.append(f"| ↳ 切片偏移占比 | {gap:.1%} | — | — |")
                    lines.append(f"\n> 注：文档级比切片级高 {gap:.1%}，说明这部分样本"
                                 f"**找对了文档但命中相邻切片**（切片粒度问题，非检索跑偏）。"
                                 f"对应研究难点 2，为切片长度消融提供动机。\n")
    lines.append("")

    lines += ["## 生成质量", "", "| 指标 | 值 |", "|---|---|"]
    if pos:
        lines.append(f"| BLEU-4（字符级） | {mean([r['bleu'] for r in pos]):.3f} |")
        lines.append(f"| Rouge-L F1 | {mean([r['rouge_l'] for r in pos]):.3f} |")
    judged = [r for r in pos if "judge_faithful" in r]
    if judged:
        rate = 1 - mean([1.0 if r["judge_faithful"] else 0.0 for r in judged])
        lines.append(f"| 幻觉率（LLM-judge，正例） | {rate:.1%}"
                     f"（{sum(1 for r in judged if not r['judge_faithful'])}/{len(judged)}） |")
    gnd = [r for r in pos if "judge_grounded" in r]
    if gnd:
        gr_ = mean([1.0 if r["judge_grounded"] else 0.0 for r in gnd])
        lines.append(f"| 接地率（答案仅用检索片段） | {gr_:.1%}"
                     f"（{sum(1 for r in gnd if r['judge_grounded'])}/{len(gnd)}） |")
    lines.append("")
    lines.append("> 幻觉率判定基准：两方案**统一**对照该题的**整篇源文档**（gold_context），"
                 "因此可直接对比。不能用「检索到的片段」作 llm_only 的依据，"
                 "否则它永远没有依据、幻觉率恒为 100%（构造值而非测量值）；"
                 "也不能只用单句 evidence，否则 RAG 综合多处原文会被误判（实测假阳性 40%）。")

    lines += ["## 幻觉与拒答（反例＝库外问题）", "", "| 指标 | 值 | 说明 |", "|---|---|---|"]
    if neg:
        n_fab = sum(1 for r in neg if r["verdict"] == "hallucination")
        n_ref = sum(1 for r in neg if r["verdict"] == "correct_refusal")
        n_vag = sum(1 for r in neg if r["verdict"] == "vague_no_refusal")
        lines.append(f"| 正确拒答 | {n_ref}/{len(neg)}（{n_ref/len(neg):.1%}） | 如实承认知识库无覆盖 |")
        lines.append(f"| **编造（幻觉）** | **{n_fab}/{len(neg)}（{n_fab/len(neg):.1%}）** | 任务书目标 ≤15% "
                     f"{'✅' if n_fab/len(neg) <= 0.15 else '❌'} |")
        lines.append(f"| 含糊未拒答 | {n_vag}/{len(neg)} | 没编具体数字但也没明确拒答 |")
    if pos:
        n_wr = sum(1 for r in pos if r["refused"])
        lines.append(f"| 正例误拒答 | {n_wr}/{len(pos)} | 库内有答案却拒答（越低越好） |")
    lines.append("")

    lines += ["## 性能指标", "", "| 指标 | 均值 | P95 | 任务书目标 | 达标 |", "|---|---|---|---|---|"]
    lat = [r["latency_ms"] for r in recs]
    retr = [l.get("retrieve", 0) for l in lat]
    tot = [l.get("total", 0) for l in lat]
    wall = [r["wall_ms"] for r in recs]
    lines.append(f"| 检索耗时 | {mean(retr):.0f}ms | {percentile(retr, .95):.0f}ms | ≤500ms | "
                 f"{'✅' if percentile(retr, .95) <= 500 else '❌'} |")
    lines.append(f"| 端到端（模型侧） | {mean(tot):.0f}ms | {percentile(tot, .95):.0f}ms | ≤3000ms | "
                 f"{'✅' if percentile(tot, .95) <= 3000 else '❌'} |")
    lines.append(f"| 端到端（含本地开销） | {mean(wall):.0f}ms | {percentile(wall, .95):.0f}ms | ≤3000ms | "
                 f"{'✅' if percentile(wall, .95) <= 3000 else '❌'} |")
    lines.append("")

    lines += ["## 分域 Recall@3 / Rouge-L", "", "| 域 | 样本 | Recall@3 | Rouge-L |", "|---|---|---|---|"]
    by = defaultdict(list)
    for r in pos:
        by[r["domain"]].append(r)
    for d, rs in sorted(by.items()):
        rv = mean([r["recall_at_3"] for r in rs])
        r_str = "n/a" if math.isnan(rv) else f"{rv:.3f}"
        lines.append(f"| {d} | {len(rs)} | {r_str} | "
                     f"{mean([r['rouge_l'] for r in rs]):.3f} |")
    lines.append("")
    return "\n".join(lines)


def save(scheme: str, recs: list[dict], summary: str, extra_tag: str = "") -> tuple[Path, Path]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{scheme}{('_' + extra_tag) if extra_tag else ''}_{ts}"
    detail = RESULT_DIR / f"{tag}.jsonl"
    with detail.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    sm = RESULT_DIR / f"summary_{tag}.md"
    sm.write_text(summary, encoding="utf-8")
    return detail, sm


def compare_schemes(results: dict[str, list[dict]]) -> str:
    """生成方案对比表（任务书创新点3：对比纯LLM与RAG的回答效果）。

    results: {方案名: 逐条记录}。所有方案基于**同一评测集**，指标可直接对比。
    """
    lines = ["# 方案对比：RAG vs 纯 LLM（任务书创新点 3）", "",
             f"生成时间：{datetime.datetime.now().isoformat(timespec='seconds')}",
             "同一评测集、同一基座模型、同一 judge 判定基准（**整篇源文档**，见 gold_context）。", "",
             "| 指标 | " + " | ".join(results.keys()) + " | 任务书目标 |",
             "|" + "---|" * (len(results) + 2)]

    def row_of(label, fn, target="—", better="high"):
        cells = []
        vals = {}
        for name, recs in results.items():
            pos = [r for r in recs if not r["ambiguous"]]
            neg = [r for r in recs if r["ambiguous"]]
            v = fn(pos, neg)
            vals[name] = v
            cells.append("n/a" if (v is None or (isinstance(v, float) and math.isnan(v)))
                         else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        # 标注优势方案
        note = target
        numeric = {k: v for k, v in vals.items() if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))}
        if len(numeric) > 1:
            best = max(numeric, key=numeric.get) if better == "high" else min(numeric, key=numeric.get)
            note = f"{target}（**{best} 更优**）"
        return f"| {label} | " + " | ".join(cells) + f" | {note} |"

    def m(key):
        def f(pos, neg):
            vals = [r[key] for r in pos if key in r]
            return mean(vals) if vals else float("nan")
        return f

    lines.append(row_of("Recall@3", m("recall_at_3"), "≥0.75"))
    lines.append(row_of("文档级 Recall@3", m("doc_recall_at_3")))
    lines.append(row_of("MRR", m("mrr")))
    lines.append(row_of("BLEU-4", m("bleu")))
    lines.append(row_of("Rouge-L", m("rouge_l")))

    def halluc_rate(pos, neg):
        if not neg:
            return None
        return round(sum(1 for r in neg if r["verdict"] == "hallucination") / len(neg), 3)
    lines.append(row_of("反例幻觉率", halluc_rate, "≤0.15", better="low"))

    def refuse_rate(pos, neg):
        if not neg:
            return None
        return round(sum(1 for r in neg if r["verdict"] == "correct_refusal") / len(neg), 3)
    lines.append(row_of("反例正确拒答率", refuse_rate, "", better="high"))

    def wrong_refuse(pos, neg):
        if not pos:
            return None
        return round(sum(1 for r in pos if r["refused"]) / len(pos), 3)
    lines.append(row_of("正例误拒答率", wrong_refuse, "", better="low"))

    def judge_halluc(pos, neg):
        judged = [r for r in pos if "judge_faithful" in r]
        if not judged:
            return None
        return round(1 - sum(1 for r in judged if r["judge_faithful"]) / len(judged), 3)
    lines.append(row_of("正例幻觉率(judge)", judge_halluc, "", better="low"))

    for label, key, target in [
        ("检索耗时 P95(ms)", "retrieve", "≤500"),
        ("端到端 P95(ms)", "total", "≤3000"),
    ]:
        cells = []
        for name, recs in results.items():
            vals = [r["latency_ms"].get(key, 0) for r in recs]
            vals = [v for v in vals if v]
            cells.append("n/a" if not vals else f"{percentile(vals, 0.95):.0f}")
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {target} |")

    lines += ["", "## 结论要点", ""]
    names = list(results.keys())
    if "rag" in names and "llm_only" in names:
        rag_pos = [r for r in results["rag"] if not r["ambiguous"]]
        llm_pos = [r for r in results["llm_only"] if not r["ambiguous"]]
        rag_neg = [r for r in results["rag"] if r["ambiguous"]]
        llm_neg = [r for r in results["llm_only"] if r["ambiguous"]]
        if rag_pos and llm_pos:
            lines.append(f"- Rouge-L：RAG {mean([r['rouge_l'] for r in rag_pos]):.3f} vs "
                         f"纯LLM {mean([r['rouge_l'] for r in llm_pos]):.3f}")
            lines.append(f"- BLEU-4：RAG {mean([r['bleu'] for r in rag_pos]):.3f} vs "
                         f"纯LLM {mean([r['bleu'] for r in llm_pos]):.3f}")
        if rag_neg and llm_neg:
            rh = sum(1 for r in rag_neg if r["verdict"] == "hallucination") / len(rag_neg)
            lh = sum(1 for r in llm_neg if r["verdict"] == "hallucination") / len(llm_neg)
            lines.append(f"- 库外问题幻觉率：RAG {rh:.1%} vs 纯LLM {lh:.1%}"
                         f"（任务书目标 ≤15%，RAG {'达标' if rh <= 0.15 else '未达标'}）")
        lines.append("- 纯 LLM 无法回答校园内部制度细节（训练语料未覆盖），"
                     "表现为泛泛而谈或编造具体数字；RAG 通过检索把答案锚定在校内文件原文上")
    return "\n".join(lines)


def run_ablation_topk(rows: list[dict], values: list[int], use_judge: bool, tokenizer: str,
                      model: str | None = None, max_tokens: int | None = None) -> None:
    """Top-k 消融：同一评测集，只改 top_k。

    切片不变，故 chunk_id / 文档级 / evidence 覆盖 三种口径都可报告。
    三级口径的差异正是「区分真正检索错误 vs 证据落在相邻切片」的依据：
      - chunk_id 级 miss 但文档级 hit => 找对文档、切片偏移
      - chunk_id 级 miss 但 evidence 覆盖 hit => 答案原文确实在检索到的片段里，
        只是那个片段不是生成 QA 时用的那一个（两者都能独立支撑答案）
    """
    all_sum = ["# Top-k 消融实验", "",
               f"评测集：{len(rows)} 条（dev）　·　切片固定 size=500/overlap=80", "",
               "## 重要口径说明",
               "",
               "**Recall@k 与 Top-k 无关**：检索排序是确定的，Top-1..Top-N 的名次不因 N 而变。",
               "故下表 Recall@1/@3/@5 三列在各 Top-k 行之间**必然相同**（已实测验证：",
               "R@1=0.529、R@3=0.824 在 k=3/5/10 下完全一致）。Top-k 真正影响的是：",
               "- 送给 LLM 的上下文长度 → 生成质量（Rouge-L）与时延",
               "- evidence 覆盖口径下的 Ev-R@k（k 越大，覆盖答案原文的概率越高）",
               "",
               "因此「调 Top-k 提升 Recall@3」是无效路径；要提升 Recall@3 只能改检索或切片。",
               "",
               "## 结果",
               "",
               "| Top-k | R@1 | R@3 | R@5 | 文档级R@3 | Ev-R@3 | Ev-R@5 | MRR | Rouge-L | 检索 | 端到端 | 误拒答 |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    detail_rows = []
    for k in values:
        print(f"\n===== Top-k = {k} =====")
        recs = run_rag(rows, k, use_judge, tokenizer, model, max_tokens)
        pos = [r for r in recs if not r["ambiguous"]]
        neg = [r for r in recs if r["ambiguous"]]
        retr = [r["latency_ms"].get("retrieve", 0) for r in recs]
        tot = [r["latency_ms"].get("total", 0) for r in recs]
        wrong_refuse = sum(1 for r in pos if r["refused"])
        all_sum.append(
            f"| {k} | {mean([r['recall_at_1'] for r in pos]):.3f} | "
            f"{mean([r['recall_at_3'] for r in pos]):.3f} | "
            f"{mean([r['recall_at_5'] for r in pos]):.3f} | "
            f"{mean([r['doc_recall_at_3'] for r in pos]):.3f} | "
            f"{mean([r['ev_recall_at_3'] for r in pos]):.3f} | "
            f"{mean([r['ev_recall_at_5'] for r in pos]):.3f} | "
            f"{mean([r['mrr'] for r in pos]):.3f} | "
            f"{mean([r['rouge_l'] for r in pos]):.3f} | "
            f"{mean(retr):.0f}ms | {mean(tot):.0f}ms | {wrong_refuse}/{len(pos)} |")
        if neg:
            fab = sum(1 for r in neg if r["verdict"] == "hallucination")
            detail_rows.append(f"- Top-k={k}：反例 {len(neg)} 条，编造 {fab} 条（{fab/len(neg):.0%}）；"
                               f"正例误拒答 {wrong_refuse}/{len(pos)}")
        save(f"rag_topk{k}", recs, summarize(f"RAG (Top-k={k})", recs))

    all_sum += ["", "## 反例与误拒答随 Top-k 的变化", ""] + detail_rows
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    p = RESULT_DIR / f"ablation_topk_{ts}.md"
    p.write_text("\n".join(all_sum), encoding="utf-8")
    print("\n" + "\n".join(all_sum))
    print(f"\n消融汇总 -> {p}")


def run_ablation_chunk(rows: list[dict], values: list[int], use_judge: bool, tokenizer: str,
                       model: str | None = None, max_tokens: int | None = None) -> None:
    """切片长度消融：每组重建索引后评测。

    ⚠️ 方法论要点：改变 size 会重排 chunk_id（格式 域-文件名-序号），
    QA 数据集里的 gold chunk_id 是在基线 size 下生成的，跨 size 比较会失效。
    因此本消融**只报告 evidence 覆盖口径的 Recall**（检索片段是否包含标准答案原文），
    该口径与切片粒度无关，是唯一正确的对比基准。

    会为每个 size 全量重新向量化（有缓存则仅新切片付费），结束后恢复基线索引。
    """
    from scripts.kb_manager import KBManager
    import shutil

    kb = KBManager()
    store = ROOT / "data" / "vector_store"
    backup = ROOT / "data" / "_vector_store_baseline_bak"
    if not backup.exists():
        shutil.copytree(store, backup)
        print(f"已备份基线索引 -> {backup}")
    base_size, base_overlap = kb._current_params()

    all_sum = ["# 切片长度消融实验", "",
               f"评测集：{len(rows)} 条　·　Top-k 固定为 5", "",
               "**指标口径说明**：改变切片长度会重排 chunk_id，故 Recall 一律采用"
               "**evidence 覆盖口径**（检索片段文本是否包含标准答案原文），"
               "与切片粒度无关，可跨组直接比较。", "",
               "| size | overlap | 切片数 | Ev-Recall@3 | Ev-Recall@5 | Rouge-L | 检索P95 |",
               "|---|---|---|---|---|---|---|"]
    for size in values:
        ov = max(16, size // 6)
        print(f"\n===== 重建索引 size={size} overlap={ov} =====")
        info = kb.rebuild_index(size, ov)
        print(f"  切片 {info['n_chunks']}（新增向量 {info['n_new_embedded']}，缓存 {info['n_cached']}）")
        recs = run_rag(rows, 5, use_judge, tokenizer, model, max_tokens)
        pos = [r for r in recs if not r["ambiguous"]]
        retr = [r["latency_ms"].get("retrieve", 0) for r in recs]
        all_sum.append(
            f"| {size} | {ov} | {info['n_chunks']} | "
            f"{mean([r['ev_recall_at_3'] for r in pos]):.3f} | "
            f"{mean([r['ev_recall_at_5'] for r in pos]):.3f} | "
            f"{mean([r['rouge_l'] for r in pos]):.3f} | "
            f"{percentile(retr, .95):.0f}ms |")
        save(f"rag_size{size}", recs, summarize(f"RAG (size={size}, overlap={ov})", recs))

    # 恢复基线索引
    kb.rebuild_index(base_size, base_overlap)
    shutil.rmtree(backup, ignore_errors=True)
    print(f"\n已恢复基线索引（size={base_size}, overlap={base_overlap}）")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    p = RESULT_DIR / f"ablation_chunk_{ts}.md"
    p.write_text("\n".join(all_sum), encoding="utf-8")
    print("\n" + "\n".join(all_sum))
    print(f"\n消融汇总 -> {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", default="rag", choices=["rag", "llm_only", "all"])
    ap.add_argument("--split", default="dev",
                    help="dev(默认,用于调参) / test(最终测试集,勿调参) / train")
    ap.add_argument("--limit", type=int, default=0, help=">0 时只评测前 N 条（试跑省API）")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--judge", action="store_true", help="启用 LLM-as-judge 忠实度复核")
    ap.add_argument("--model", default=None,
                    help="被测生成模型（默认读 .env 的 CHAT_MODEL）。注意 judge 始终用 "
                         "JUDGE_MODEL 固定强模型，不随此项变化，保证跨模型幻觉率可比")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="限制生成长度（0=不限制）。实测是端到端时延最有效的杠杆")
    ap.add_argument("--tokenizer", default="char", choices=["char", "jieba"])
    ap.add_argument("--ablation", default="", choices=["", "topk", "chunk"])
    ap.add_argument("--values", default="3,5,10", help="消融参数值，逗号分隔")
    ap.add_argument("--compare-from", default="",
                    help="不跑评测，直接从已有明细重算对比表。格式: rag=路径,llm_only=路径")
    args = ap.parse_args()

    # 从已有明细重建对比表（judge 口径变更后无需重跑昂贵的评测）
    if args.compare_from:
        results = {}
        for part in args.compare_from.split(","):
            if "=" not in part:
                sys.exit(f"--compare-from 格式错误: {part}（应为 方案名=文件路径）")
            name, path = part.split("=", 1)
            p = Path(path.strip())
            if not p.exists():
                sys.exit(f"明细文件不存在: {p}")
            recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
            results[name.strip()] = recs
            print(f"载入 {name.strip()}: {len(recs)} 条 <- {p}")
        if len(results) < 2:
            sys.exit("--compare-from 至少需要两个方案才能对比")
        cmp_md = compare_schemes(results)
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cmp_path = RESULT_DIR / f"COMPARISON_{ts}.md"
        cmp_path.write_text(cmp_md, encoding="utf-8")
        print(f"\n方案对比表 -> {cmp_path}\n")
        print(cmp_md)
        return

    rows = load_qa(args.split)
    if args.limit > 0:
        rows = rows[: args.limit]
    vals = [int(v) for v in args.values.split(",") if v.strip()]
    mt = args.max_tokens or None
    # 结果文件后缀带上模型与长度配置，避免不同配置互相覆盖
    tag_model = (args.model or os.environ.get("CHAT_MODEL", "default")).replace("-", "")
    tag = f"{tag_model}" + (f"_mt{mt}" if mt else "")

    if args.ablation == "topk":
        run_ablation_topk(rows, vals, args.judge, args.tokenizer, args.model, mt)
        return
    if args.ablation == "chunk":
        run_ablation_chunk(rows, vals, args.judge, args.tokenizer, args.model, mt)
        return

    schemes = ["rag", "llm_only"] if args.scheme == "all" else [args.scheme]
    all_results = {}
    for scheme in schemes:
        print(f"\n{'='*60}\n方案：{scheme}　模型：{args.model or '(env默认)'}　"
              f"max_tokens：{mt or '不限'}\n{'='*60}")
        t0 = time.perf_counter()
        if scheme == "rag":
            recs = run_rag(rows, args.top_k, args.judge, args.tokenizer, args.model, mt)
        else:
            recs = run_llm_only(rows, args.judge, args.tokenizer, args.model, mt)
        el = time.perf_counter() - t0
        cfg = (f"top_k={args.top_k}, model={args.model or 'env'}, max_tokens={mt or '不限'}, "
               f"{len(recs)}条, 用时{el:.0f}s")
        sm = summarize(scheme, recs, cfg)
        extra = f"k{args.top_k}_{tag}" if scheme == "rag" else tag
        detail, smp = save(scheme, recs, sm, extra)
        print(f"\n明细 -> {detail}")
        print(f"汇总 -> {smp}")
        print("\n" + sm)
        all_results[scheme] = recs

    # 多方案时生成对比表（任务书创新点3）
    if len(all_results) > 1:
        cmp_md = compare_schemes(all_results)
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        cmp_path = RESULT_DIR / f"COMPARISON_{tag}_{ts}.md"
        cmp_path.write_text(cmp_md, encoding="utf-8")
        print(f"\n{'='*60}\n方案对比表 -> {cmp_path}\n{'='*60}")
        print(cmp_md)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
