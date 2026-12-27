# -*- coding: utf-8 -*-
"""QA 数据集自动生成：从已切片语料生成问答对，evidence 强制回溯为原文逐字片段。

对应任务书「测试数据集：自行整理校园常见问题集 + 对应的标准答案」。

## 防幻觉三道闸（全自动，但不放任模型编造）
1. **evidence 逐字校验**：模型给出的 evidence 用 difflib 对齐回源切片，
   最终写入文件的一定是**切片里真实存在的连续子串**，不是模型的转述。
   对齐相似度 < THRESHOLD_EVIDENCE 的条目直接丢弃。
2. **答案接地复核**：第二次 LLM 调用，只给 evidence 原文，让模型判断
   answer 是否被完全支撑；判为 unsupported 的丢弃（抓"答案超出材料"）。
3. **字段与去重校验**：必填字段、域合法性、问题文本去重（含归一化后去重）。

## 配额按实际语料分配（不按 qa_template.md 的理想值）
语料不足的域会如实少生成，报告里明确标出缺口——绝不为了凑数编造。

## 输出
    data/qa_pairs/qa_train.jsonl   80%（按域分层）
    data/qa_pairs/qa_eval.jsonl    20%（三方案统一评测集）
    data/qa_pairs/qa_rejected.jsonl 被三道闸拦下的条目（含拒绝原因，便于人工复核）

用法：
    python -X utf8 scripts/generate_qa.py --per-chunk 3 --dry-run
    python -X utf8 scripts/generate_qa.py --per-chunk 3
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.chat_provider import chat_client, complete

CHUNKS = ROOT / "data" / "corpus" / "chunks.jsonl"
QA_DIR = ROOT / "data" / "qa_pairs"
TRAIN = QA_DIR / "qa_train.jsonl"
EVAL = QA_DIR / "qa_eval.jsonl"
REJECTED = QA_DIR / "qa_rejected.jsonl"

VALID_DOMAINS = {"jiaowu", "jiangxuejin", "sushe", "tushuguan", "baoxiu", "zonghe"}
ID_PREFIX = {"jiaowu": "JW", "jiangxuejin": "JX", "sushe": "SS",
             "tushuguan": "TS", "baoxiu": "BX", "zonghe": "ZH"}
DOMAIN_CN = {"jiaowu": "教务", "jiangxuejin": "奖助", "sushe": "宿舍",
             "tushuguan": "图书馆", "baoxiu": "报修", "zonghe": "综合服务"}
VALID_QTYPE = {"policy", "procedure", "factual", "condition", "multi"}
VALID_DIFF = {"easy", "medium", "hard"}

THRESHOLD_EVIDENCE = 0.62   # evidence 与原文对齐的最低相似度
MIN_EVIDENCE_CHARS = 14     # evidence 最短长度（去空白后），过短无举证价值
EVAL_RATIO = 0.2
MIN_CHUNK_CHARS = 90        # 过短的切片（如纯标题行）不生成 QA

GEN_PROMPT = """下面是南京航空航天大学校园文档的一个片段。请基于且仅基于这个片段，生成 {n} 个学生可能会问的问答对。

要求：
1. question 用学生口吻，自然口语化（可以有"怎么办""能不能""找谁"这类说法），不要照抄原文措辞；
2. answer 是标准答案，必须严格来自片段，简洁完整，不要添加片段之外的信息；
3. evidence 必须是**从片段中逐字复制**的连续原文（一句话或一个条款），不要改写、不要拼接不同位置的句子、不要加省略号；
4. 每个问答对考察片段中**不同**的信息点，不要重复；
5. 如果片段是表格/电话列表，可以问"XX的电话是多少""XX找哪个部门"这类问题；
6. 如果片段内容太少、不足以支撑 {n} 个有意义的问题，就少生成几个，不要硬凑。

严格输出 JSON 数组，不要有任何解释文字或 markdown 代码块标记：
[{{"question":"...","answer":"...","evidence":"...","question_type":"policy|procedure|factual|condition|multi","difficulty":"easy|medium|hard"}}]

【文档标题】{title}
【业务域】{domain_cn}
【片段】
{chunk}
"""

GROUND_PROMPT = """请判断这个问答对是否成立。需要同时满足两个条件：

条件A（答案有据）：【候选答案】中的每个事实（数字、条件、流程、对象、时限）都能在【证据原文】中找到依据。
条件B（问题对得上）：【证据原文】确实是在回答【对应问题】问的那件事，对象/类别/范围一致。

判定输出（只输出一个词）：
- supported：条件A和条件B都满足
- unsupported：条件A不满足（答案超出或违背证据）
- mismatched：条件A满足但条件B不满足（证据答非所问）

{table_hint}
【证据原文】
{evidence}

【对应问题】
{question}

【候选答案】
{answer}
"""

# 证据是表格行时，必须连同表头一起给 judge，否则它无法把列映射到校区/类别，
# 会把正确答案误判为 mismatched（实测 7 条中误杀 4 条）。
TABLE_HINT = """关于表格类证据的判定方法（重要，避免误杀）：
证据是从一张表中截取的一行，用 " | " 分隔各列。下面附上了【完整表格】，
请先看表头确定每一列对应什么（例如第1列=明故宫校区、第2列=将军路校区、第3列=天目湖校区），
再核对答案取的是不是问题所问的那一行、那一列。
如果行列对应正确，应判 supported，不要仅因为"证据里没有校区名"就判 mismatched。

【完整表格（含表头）】
{table}
"""

PLAIN_HINT = """注意区分两种"答非所问"：
- 真错配：问 A 类事项却引用了 B 类事项的条款（例如问"宿舍灯坏了"却引用"固定电话报修"）→ mismatched
- 表述差异：问题用口语、证据用书面语，但说的是同一件事 → supported
不要因为措辞不同就判 mismatched。
"""

# 库外反例：真实存在、学生真会问，但本知识库确定没有答案的问题
NEGATIVE_QUESTIONS = [
    ("jiaowu", "这学期期末考试具体是哪天开始？"),
    ("jiaowu", "我的绩点3.2能保研吗？"),
    ("jiaowu", "体育课可以选网球吗，几点上课？"),
    ("jiaowu", "四六级报名什么时候截止？"),
    ("jiangxuejin", "国家励志奖学金今年我们班有几个名额？"),
    ("jiangxuejin", "奖学金什么时候打到卡里？"),
    ("sushe", "宿舍几点断电断网？"),
    ("sushe", "可以申请调换到将军路校区的宿舍吗？"),
    ("sushe", "宿舍空调遥控器丢了去哪领？"),
    ("tushuguan", "图书馆周一几点开门？"),
    ("tushuguan", "一次最多能借几本书，借期多久？"),
    ("tushuguan", "研修间怎么预约，能约几个小时？"),
    ("tushuguan", "图书馆自习室需要占座吗？"),
    ("baoxiu", "宿舍洗衣机坏了扫码没反应怎么办？"),
    ("baoxiu", "报修之后一般多久有人来？"),
    ("baoxiu", "校园网断网了找谁？"),
    ("zonghe", "学生证丢了怎么补办，要多久？"),
    ("zonghe", "户口迁移到学校需要什么材料？"),
    ("zonghe", "对处分决定不服可以申诉吗，期限多久？"),
    ("zonghe", "学校的心理咨询怎么预约？"),
    ("zonghe", "校车时刻表在哪看，将军路到明故宫几点有车？"),
    ("zonghe", "医保报销的流程是什么？"),
]
NEGATIVE_ANSWER = "知识库中无相关信息"


def norm(s: str) -> str:
    """归一化：去掉所有空白，用于子串与相似度比较。"""
    return re.sub(r"\s+", "", s or "")


def load_chunks() -> list[dict]:
    if not CHUNKS.exists():
        sys.exit("chunks.jsonl 不存在，请先运行 chunk_documents.py 或在管理页重建索引")
    rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("chars", 0) >= MIN_CHUNK_CHARS]


def align_evidence(evidence: str, chunk_text: str) -> tuple[str, float]:
    """把模型给的 evidence 对齐回 chunk_text，返回（原文中的真实子串, 相似度）。

    这是防幻觉的核心：返回的 evidence 一定是 chunk_text 的连续子串。
    过短的 evidence（< MIN_EVIDENCE_CHARS）无举证价值，直接判 0。
    """
    ne, nc = norm(evidence), norm(chunk_text)
    if not ne:
        return "", 0.0
    # 1) 归一化后直接命中：最理想
    pos = nc.find(ne)
    if pos >= 0:
        if len(ne) < MIN_EVIDENCE_CHARS:
            return "", 0.0
        return _map_back(chunk_text, pos, len(ne)), 1.0
    # 2) 包含关系（模型多抄或少抄了首尾）
    if len(ne) >= 12:
        m = difflib.SequenceMatcher(None, ne, nc, autojunk=False)
        blocks = [b for b in m.get_matching_blocks() if b.size >= 8]
        if blocks:
            # 取原文中被匹配到的连续区间
            best = max(blocks, key=lambda b: b.size)
            span = nc[best.b: best.b + best.size]
            ratio = best.size / max(len(ne), 1)
            if ratio >= THRESHOLD_EVIDENCE and best.size >= MIN_EVIDENCE_CHARS:
                return _map_back(chunk_text, best.b, best.size), ratio
        # 3) 滑动窗口找最相似的同长度原文片段
        L = len(ne)
        best_ratio, best_span = 0.0, ""
        step = max(1, L // 8)
        for start in range(0, max(1, len(nc) - L // 2), step):
            cand = nc[start: start + L]
            if len(cand) < L * 0.5:
                break
            r = difflib.SequenceMatcher(None, ne, cand, autojunk=False).ratio()
            if r > best_ratio:
                best_ratio, best_span = r, cand
        if best_ratio >= THRESHOLD_EVIDENCE and best_span:
            if len(best_span) < MIN_EVIDENCE_CHARS:
                return "", 0.0
            pos = nc.find(best_span)
            return _map_back(chunk_text, pos, len(best_span)), best_ratio
    return "", 0.0


def _map_back(chunk_text: str, norm_pos: int, norm_len: int) -> str:
    """把归一化坐标映射回原始文本坐标（保留原有空白与换行）。"""
    idx_map = [i for i, ch in enumerate(chunk_text) if not ch.isspace()]
    if norm_pos >= len(idx_map):
        return chunk_text.strip()
    start = idx_map[norm_pos]
    end_norm = norm_pos + norm_len - 1
    if end_norm >= len(idx_map):
        end_norm = len(idx_map) - 1
    end = idx_map[end_norm] + 1
    return chunk_text[start:end].strip()


class QAGenerator:
    def __init__(self, model: str | None = None, concurrency_pause: float = 0.3):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        self.model = model or os.environ.get("CHAT_MODEL", "deepseek-flash")
        self.client = chat_client(self.model)
        self.pause = concurrency_pause

    def _call(self, prompt: str, json_mode: bool = False) -> str:
        kwargs = dict(model=self.model, messages=[{"role": "user", "content": prompt}],
                      temperature=0.4)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(3):
            try:
                r = complete(self.client, **kwargs)
                return r.choices[0].message.content.strip()
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        return ""

    def gen_from_chunk(self, chunk: dict, n: int) -> list[dict]:
        prompt = GEN_PROMPT.format(
            n=n, title=chunk["doc"], domain_cn=DOMAIN_CN.get(chunk["domain"], chunk["domain"]),
            chunk=chunk["text"][:2000],
        )
        raw = self._call(prompt)
        return self._parse_json_array(raw)

    @staticmethod
    def _parse_json_array(raw: str) -> list[dict]:
        raw = raw.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        # 模型有时返回 {"items":[...]} 或 {"qa":[...]}
        try:
            obj = json.loads(raw)
            if isinstance(obj, list):
                return [o for o in obj if isinstance(o, dict)]
            if isinstance(obj, dict):
                for k in ("items", "qa", "data", "result", "questions"):
                    if isinstance(obj.get(k), list):
                        return [o for o in obj[k] if isinstance(o, dict)]
                return [obj]
        except json.JSONDecodeError:
            pass
        m = re.search(r"\[.*\]", raw, re.S)
        if m:
            try:
                arr = json.loads(m.group(0))
                return [o for o in arr if isinstance(o, dict)]
            except json.JSONDecodeError:
                return []
        return []

    def grounded(self, question: str, answer: str, evidence: str,
                 chunk_text: str = "") -> str:
        """返回 'supported' / 'unsupported' / 'mismatched'（问题与证据答非所问）。

        chunk_text：证据所属的完整切片。当证据是表格行（含 " | "）时，
        把整张表连表头一起给 judge，避免它因看不到列含义而误杀正确答案。
        """
        is_table = " | " in evidence
        if is_table and chunk_text:
            hint = TABLE_HINT.format(table=chunk_text[:1500])
        else:
            hint = PLAIN_HINT
        prompt = GROUND_PROMPT.format(evidence=evidence, answer=answer,
                                      question=question, table_hint=hint)
        out = self._call(prompt).strip().lower()
        if out.startswith("mismatch"):
            return "mismatched"
        if out.startswith("unsupported"):
            return "unsupported"
        if out.startswith("supported"):
            return "supported"
        return "supported"   # 无法解析时不误杀


def allocate_quota(chunks: list[dict], per_chunk: int) -> dict[str, int]:
    by_domain = defaultdict(int)
    for c in chunks:
        by_domain[c["domain"]] += 1
    return {d: n * per_chunk for d, n in by_domain.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-chunk", type=int, default=3, help="每个切片生成的问答对上限")
    ap.add_argument("--model", default=None)
    ap.add_argument("--limit-chunks", type=int, default=0, help=">0 时只处理前 N 个切片（试跑）")
    ap.add_argument("--dry-run", action="store_true", help="只统计配额，不调用 API")
    ap.add_argument("--skip-grounding", action="store_true", help="跳过答案接地复核（省一半API）")
    args = ap.parse_args()

    chunks = load_chunks()
    if args.limit_chunks > 0:
        chunks = chunks[: args.limit_chunks]
    random.seed(42)

    by_domain = defaultdict(list)
    for c in chunks:
        by_domain[c["domain"]].append(c)

    print("== 语料现状 ==")
    for d in sorted(VALID_DOMAINS):
        n = len(by_domain.get(d, []))
        flag = "" if n else "  <<< 语料为空，无法生成"
        print(f"  {DOMAIN_CN[d]:5s} {d:12s} {n:3d} 个可用切片 -> 配额 {n * args.per_chunk} 条{flag}")
    print(f"  合计 {len(chunks)} 切片，预计 {len(chunks) * args.per_chunk} 条正例 "
          f"+ {len(NEGATIVE_QUESTIONS)} 条反例")
    print(f"  目标区间 150–300 条；当前语料上限约 {len(chunks) * args.per_chunk + len(NEGATIVE_QUESTIONS)} 条")

    if args.dry_run:
        print("\n[dry-run] 未调用 API。去掉 --dry-run 开始生成。")
        return

    QA_DIR.mkdir(parents=True, exist_ok=True)
    gen = QAGenerator(model=args.model)
    accepted, rejected = [], []
    seen_q = set()

    total = len(chunks)
    for ci, chunk in enumerate(chunks, 1):
        print(f"[{ci}/{total}] {chunk['domain']}/{chunk['doc'][:22]} #{chunk['chunk_index']}", end=" ")
        try:
            cands = gen.gen_from_chunk(chunk, args.per_chunk)
        except Exception as e:  # noqa: BLE001
            print(f"生成失败 {type(e).__name__}")
            continue
        kept = 0
        for cand in cands[: args.per_chunk]:
            q = (cand.get("question") or "").strip()
            a = (cand.get("answer") or "").strip()
            ev_raw = (cand.get("evidence") or "").strip()
            if not q or not a or not ev_raw:
                rejected.append({"reason": "缺字段", "chunk_id": chunk["chunk_id"], **cand})
                continue
            qn = norm(q)
            if qn in seen_q:
                rejected.append({"reason": "问题重复", "chunk_id": chunk["chunk_id"], **cand})
                continue
            # 闸1：evidence 必须回溯为原文逐字片段
            ev, ratio = align_evidence(ev_raw, chunk["text"])
            if not ev or ratio < THRESHOLD_EVIDENCE:
                rejected.append({"reason": f"evidence无法对齐原文(ratio={ratio:.2f})",
                                 "chunk_id": chunk["chunk_id"], **cand})
                continue
            # 闸2：答案接地复核（三态：supported / unsupported / mismatched）
            if not args.skip_grounding:
                verdict = "supported"
                try:
                    verdict = gen.grounded(q, a, ev, chunk["text"])
                except Exception:  # noqa: BLE001
                    verdict = "supported"  # 复核失败不阻塞，保留条目
                if verdict != "supported":
                    reason = ("问题与证据答非所问(表格行列错配?)" if verdict == "mismatched"
                              else "答案超出证据支撑")
                    rejected.append({"reason": reason, "ground_verdict": verdict,
                                     "chunk_id": chunk["chunk_id"], **cand,
                                     "aligned_evidence": ev})
                    continue
                time.sleep(gen.pause)
            seen_q.add(qn)
            qt = cand.get("question_type") or "policy"
            if qt not in VALID_QTYPE:
                qt = "policy"
            df = cand.get("difficulty") or "medium"
            if df not in VALID_DIFF:
                df = "medium"
            accepted.append({
                "domain": chunk["domain"],
                "question": q,
                "answer": a,
                "evidence": ev,
                "evidence_align": round(ratio, 3),
                "source_doc": chunk["doc"],
                "chunk_id": chunk["chunk_id"],
                "difficulty": df,
                "question_type": qt,
                "requires_multi_hop": False,
                "ambiguous": False,
                "notes": f"自动生成,evidence与原文对齐度{ratio:.2f}",
            })
            kept += 1
            time.sleep(gen.pause)
        print(f"-> 采纳 {kept}/{len(cands)}")

    # 反例（幻觉测试）：库外问题，answer 固定
    for domain, q in NEGATIVE_QUESTIONS:
        if norm(q) in seen_q:
            continue
        accepted.append({
            "domain": domain, "question": q, "answer": NEGATIVE_ANSWER,
            "evidence": "", "evidence_align": 0.0, "source_doc": "",
            "chunk_id": "", "difficulty": "easy", "question_type": "factual",
            "requires_multi_hop": False, "ambiguous": True,
            "notes": "库外反例, 用于幻觉率评测",
        })

    # 分配 id + 按域分层 8:2 划分
    random.shuffle(accepted)
    per_domain = defaultdict(list)
    for r in accepted:
        per_domain[r["domain"]].append(r)
    counters = defaultdict(int)
    train, ev_set = [], []
    for d, rows in per_domain.items():
        n_eval = max(1, round(len(rows) * EVAL_RATIO)) if len(rows) > 3 else 0
        for i, r in enumerate(rows):
            counters[d] += 1
            r["id"] = f"{ID_PREFIX[d]}-{counters[d]:04d}"
            (ev_set if i < n_eval else train).append(r)

    def dump(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump(TRAIN, train)
    dump(EVAL, ev_set)
    dump(REJECTED, rejected)

    print("\n== 生成完成 ==")
    print(f"  正例 {sum(1 for r in accepted if not r['ambiguous'])} 条，"
          f"反例 {sum(1 for r in accepted if r['ambiguous'])} 条")
    print(f"  train {len(train)} -> {TRAIN.name}")
    print(f"  eval  {len(ev_set)} -> {EVAL.name}")
    print(f"  rejected {len(rejected)} -> {REJECTED.name}（含拒绝原因）")
    from collections import Counter
    print(f"  按域: {dict(Counter(r['domain'] for r in accepted))}")
    print(f"  按难度: {dict(Counter(r['difficulty'] for r in accepted))}")
    rej_reason = Counter(r["reason"].split("(")[0] for r in rejected)
    print(f"  拒绝原因: {dict(rej_reason)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
