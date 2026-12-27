# -*- coding: utf-8 -*-
"""评测指标实现：Recall@k、MRR、BLEU、Rouge-L、幻觉率。

对应任务书量化指标：
    检索：Recall@k（目标 Recall@3 ≥ 0.75）、MRR
    问答：幻觉率（目标 ≤15%）、回答相关性
    性能：端到端时延 ≤3s、检索耗时 ≤500ms

设计说明：
    - Recall@k / MRR 用 **gold chunk_id 精确匹配**，无需人工标注相关性。
      QA 生成时已记录每条问答的来源切片，这就是天然的 gold label。
    - BLEU / Rouge-L 面向中文：默认按字符切分（char-level），
      装了 jieba 时可切到词级（--tokenizer jieba），两者都在论文里报告更稳妥。
    - 幻觉率分两类口径：
        a) 反例拒答率：库外问题上，模型是否如实拒答（不编造）
        b) 正例忠实度：库内问题上，答案是否超出 evidence 支撑（LLM-as-judge）

纯计算模块，不发网络请求（LLM judge 在 hallucination.py 里）。
"""
from __future__ import annotations

import math
import re
from collections import Counter

# ---------- 分词 ----------
_JIEBA = None


def tokenize(text: str, mode: str = "char") -> list[str]:
    """中文分词。mode='char' 字符级；'jieba' 词级（需安装 jieba）。"""
    text = re.sub(r"\s+", "", text or "")
    if mode == "jieba":
        global _JIEBA
        if _JIEBA is None:
            try:
                import jieba
                _JIEBA = jieba
            except ImportError:
                _JIEBA = False
        if _JIEBA:
            return [t for t in _JIEBA.lcut(text) if t.strip()]
    return list(text)


# ---------- 检索指标 ----------
def recall_at_k(retrieved_ids: list[str], gold_ids: list[str] | str, k: int) -> float:
    """Recall@k：top-k 检索结果中命中的 gold 片段比例。

    gold_ids 可为单个 chunk_id 或列表（一题多证据）。
    """
    gold = {gold_ids} if isinstance(gold_ids, str) else set(gold_ids)
    gold.discard("")
    if not gold:
        return float("nan")   # 反例无 gold，不参与检索指标
    hit = gold & set(retrieved_ids[:k])
    return len(hit) / len(gold)


def mrr(retrieved_ids: list[str], gold_ids: list[str] | str) -> float:
    """MRR：第一个命中 gold 的排名的倒数（未命中记 0）。"""
    gold = {gold_ids} if isinstance(gold_ids, str) else set(gold_ids)
    gold.discard("")
    if not gold:
        return float("nan")
    for i, rid in enumerate(retrieved_ids, 1):
        if rid in gold:
            return 1.0 / i
    return 0.0


def evidence_hit(retrieved_texts: list[str], gold_evidence: str) -> int:
    """返回 top-k 中第一个**包含 gold evidence 原文**的排名（1-based），未命中返回 0。

    与切片粒度无关：只要某个检索片段的文本覆盖了标准答案原文，即算命中。
    这是切片长度消融的**唯一正确 gold 口径**——改变 size 会重排 chunk_id，
    用 chunk_id 匹配会让消融结果失去意义（同一个 id 指向不同文本）。
    """
    gold = re.sub(r"\s+", "", gold_evidence or "")
    if len(gold) < 8:
        return 0     # 过短的 evidence 容易误命中，不参与
    for i, t in enumerate(retrieved_texts, 1):
        if gold in re.sub(r"\s+", "", t or ""):
            return i
    return 0


def evidence_recall_at_k(retrieved_texts: list[str], gold_evidence: str, k: int) -> float:
    """evidence 覆盖口径的 Recall@k（单 gold，故为 0 或 1）。"""
    rank = evidence_hit(retrieved_texts, gold_evidence)
    if rank == 0:
        return float("nan") if not gold_evidence else 0.0
    return 1.0 if rank <= k else 0.0


def doc_recall_at_k(retrieved_docs: list[str], gold_doc: str, k: int) -> float:
    """文档级 Recall@k：top-k 是否命中 gold 所在**文档**（不要求同一切片）。

    与切片级 Recall@k 配合看，可区分两类失败：
      - 文档级也 miss  => 检索完全跑偏（如域词把无关文档拉高）
      - 文档级 hit 但切片级 miss => 找对了文件，但切片粒度/位置偏移
        （切片有 overlap，相邻片常仍含答案上下文，实际危害较小）
    """
    if not gold_doc:
        return float("nan")
    return 1.0 if gold_doc in set(retrieved_docs[:k]) else 0.0


# ---------- 生成指标 ----------
def bleu(candidate: str, references: list[str], max_n: int = 4,
         tokenizer: str = "char") -> float:
    """BLEU-N（带 brevity penalty），返回 0–1。"""
    cand = tokenize(candidate, tokenizer)
    if not cand:
        return 0.0
    refs = [tokenize(r, tokenizer) for r in references if r]
    refs = [r for r in refs if r]
    if not refs:
        return 0.0

    # 修正的 n-gram 精度
    log_avg, weight_sum = 0.0, 0.0
    for n in range(1, max_n + 1):
        w = 1.0 / max_n
        cand_ngrams = Counter(tuple(cand[i:i + n]) for i in range(len(cand) - n + 1))
        if not cand_ngrams:
            return 0.0        # 候选太短，无法构成 n-gram
        max_ref = Counter()
        for r in refs:
            rn = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            for g, c in rn.items():
                max_ref[g] = max(max_ref[g], c)
        clipped = sum(min(c, max_ref.get(g, 0)) for g, c in cand_ngrams.items())
        total = sum(cand_ngrams.values())
        p = clipped / total if total else 0.0
        if p == 0:
            return 0.0        # 平滑前直接 0（标准 BLEU 行为）
        log_avg += w * math.log(p)
        weight_sum += w

    # brevity penalty
    ref_len = min((len(r) for r in refs), key=lambda L: abs(L - len(cand)))
    bp = 1.0 if len(cand) > ref_len else math.exp(1 - ref_len / max(len(cand), 1))
    return bp * math.exp(log_avg / weight_sum) if weight_sum else 0.0


def rouge_l(candidate: str, reference: str, tokenizer: str = "char") -> dict:
    """Rouge-L（基于最长公共子序列），返回 precision/recall/f1（0–1）。"""
    c = tokenize(candidate, tokenizer)
    r = tokenize(reference, tokenizer)
    if not c or not r:
        return {"p": 0.0, "r": 0.0, "f": 0.0, "lcs": 0}
    # LCS 长度（滚动数组，避免 O(n*m) 内存）
    prev = [0] * (len(r) + 1)
    for i in range(1, len(c) + 1):
        cur = [0] * (len(r) + 1)
        ci = c[i - 1]
        for j in range(1, len(r) + 1):
            cur[j] = prev[j - 1] + 1 if ci == r[j - 1] else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[len(r)]
    p = lcs / len(c)
    rc = lcs / len(r)
    f = 2 * p * rc / (p + rc) if (p + rc) else 0.0
    return {"p": round(p, 4), "r": round(rc, 4), "f": round(f, 4), "lcs": lcs}


# ---------- 幻觉判定 ----------
REFUSAL_PATTERNS = (
    "知识库中无相关信息", "知识库无法回答", "参考资料中没有",
    "未找到相关信息", "建议咨询相关部门", "我无法确定", "无法确定",
)

# 答案中出现这些"具体断言"模式，而问题又是库外反例 => 判为编造
SPECIFIC_CLAIM = re.compile(
    r"\d+\s*(?:元|天|小时|分钟|次|周|个月|个工作日|分|%|％)"
    r"|(?:每(?:日|周|月|学年|学期)|截止|期限|不超过|至少|应当|须)"
)


def is_refusal(answer: str) -> bool:
    """答案是否为如实拒答。"""
    a = (answer or "").strip()
    if not a:
        return True
    return any(p in a for p in REFUSAL_PATTERNS)


def hallucination_flags(answer: str, is_negative_question: bool) -> dict:
    """幻觉标记（规则层，零成本初筛）。

    对反例（库外问题）：拒答 = 正确；未拒答且含具体断言 = 编造。
    对正例：规则层不判，交给 LLM-as-judge（见 hallucination.py）。
    """
    refused = is_refusal(answer)
    if is_negative_question:
        has_claim = bool(SPECIFIC_CLAIM.search(answer or ""))
        return {
            "refused": refused,
            "fabricated": (not refused) and has_claim,
            # 反例上：编造即幻觉；泛泛而谈但没给具体数字，算"未编造但未拒答"
            "verdict": "hallucination" if ((not refused) and has_claim)
                       else ("correct_refusal" if refused else "vague_no_refusal"),
        }
    return {"refused": refused, "fabricated": False, "verdict": "needs_judge"}


# ---------- 聚合 ----------
def mean(vals: list[float]) -> float:
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return round(sum(vals) / len(vals), 4) if vals else float("nan")


def percentile(vals: list[float], p: float) -> float:
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return 0.0
    return round(vals[min(len(vals) - 1, int(len(vals) * p))], 1)
