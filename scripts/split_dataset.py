# -*- coding: utf-8 -*-
"""数据集划分：train / dev / test 三份分离。

对应评测方法学要求：
    - test  = 最终测试集，**只用于报告结果**，不参与任何调参
    - dev   = 验证集，用于 Top-k / 切片长度 / prompt 调优
    - train = LoRA 微调训练集
反复在 test 上调 prompt 会让指标虚高且无法泛化，故三份必须物理分离。

分层依据：**source_doc**（gold 分布极不均：学籍办法 54 条 vs 出国流程 2 条）
+ difficulty。按域分层不足以保证文档覆盖均衡。

反例单独配额：反例总数较少，按比例分到 dev/test，保证两者都能测幻觉率。

同时处理：
    - 剔除错标反例（语料中其实有答案的），转为正例或直接丢弃
    - 并入 expand_negatives.py 核实过的反例

用法：
    python -X utf8 -I scripts/split_dataset.py            # 划分
    python -X utf8 -I scripts/split_dataset.py --dry-run  # 只看分配，不写文件
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "data" / "qa_pairs"

# 划分比例：train / dev / test
SPLIT = (0.60, 0.20, 0.20)
ID_PREFIX = {"jiaowu": "JW", "jiangxuejin": "JX", "sushe": "SS",
             "tushuguan": "TS", "baoxiu": "BX", "zonghe": "ZH"}

# 错标反例 -> 转为正例（语料中确有答案，附 gold chunk_id 与逐字 evidence）
PROMOTE_TO_POSITIVE = [
    {
        "domain": "zonghe",
        "question": "对处分决定不服可以申诉吗，期限多久？",
        "answer": "可以。举报人或学术不端行为责任人对处理决定不服的，可在收到处理决定之日起30日内，"
                  "以书面形式向高等学校提出异议或者复核申请；异议和复核不影响处理决定的执行。",
        "evidence": "第三十三条 举报人或者学术不端行为责任人对处理决定不服的，可以在收到处理决定之日起"
                    "30日内，以书面形式向高等学校提出异议或者复核申请。",
        "evidence_align": 1.0,
        "source_doc": "高等学校预防与处理学术不端行为办法(中华人民共和国教育部令第40号)",
        "chunk_id": "jiaowu-高等学校预防与处理学术不端行为办法(中华-009",
        "difficulty": "medium",
        "question_type": "condition",
        "requires_multi_hop": False,
        "ambiguous": False,
        "notes": "原为错标反例: 语料《学术不端办法》第三十三条确有申诉期限规定，已核实并转为正例",
    },
]

# 彻底剔除的问题（既不作反例也不作正例）
DROP_QUESTIONS: set[str] = set()


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def verify_evidence(rows: list[dict]) -> list[dict]:
    """校验每条正例的 evidence 确为其 chunk_id 切片的逐字子串。不通过的剔除并报告。"""
    chunks = {r["chunk_id"]: norm(r["text"])
              for r in load_jsonl(ROOT / "data" / "corpus" / "chunks.jsonl")}
    ok, bad = [], []
    for r in rows:
        if r.get("ambiguous"):
            ok.append(r)
            continue
        cid, ev = r.get("chunk_id", ""), norm(r.get("evidence", ""))
        if cid in chunks and ev and ev in chunks[cid]:
            ok.append(r)
        else:
            bad.append(r)
    if bad:
        print(f"  ⚠ 剔除 {len(bad)} 条 evidence 校验失败的正例:")
        for r in bad[:5]:
            print(f"    - [{r.get('id')}] {r['question'][:34]} (chunk_id={r.get('chunk_id','')[:30]})")
    return ok


def stratified_split(rows: list[dict], seed: int = 42) -> dict[str, list[dict]]:
    """按 (source_doc, difficulty) 分层，层内随机划分为 train/dev/test。"""
    rnd = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        # 反例无 source_doc，按 domain 分层
        key = (r.get("source_doc") or f"NEG:{r['domain']}", r.get("difficulty", "easy"))
        groups[key].append(r)

    out = {"train": [], "dev": [], "test": []}
    for key in sorted(groups):
        items = groups[key]
        rnd.shuffle(items)
        n = len(items)
        if n == 1:
            out["train"].extend(items)      # 单条优先给 train（保证 dev/test 均衡靠多数层）
            continue
        if n == 2:
            out["train"].append(items[0])
            out["dev"].append(items[1])
            continue
        n_test = max(1, round(n * SPLIT[2]))
        n_dev = max(1, round(n * SPLIT[1]))
        n_train = n - n_test - n_dev
        if n_train < 1:                      # 极小层：至少留 1 条给 train
            n_train, n_dev, n_test = 1, max(0, n - 1), 0
        out["train"].extend(items[:n_train])
        out["dev"].extend(items[n_train:n_train + n_dev])
        out["test"].extend(items[n_train + n_dev:])
    return out


def assign_ids(rows: list[dict]) -> None:
    """按域重新分配 id，保证三份文件内 id 全局唯一且连续。"""
    counters = defaultdict(int)
    for r in sorted(rows, key=lambda x: (x["domain"], x["question"])):
        counters[r["domain"]] += 1
        r["id"] = f"{ID_PREFIX[r['domain']]}-{counters[r['domain']]:04d}"


def report(name: str, rows: list[dict]) -> None:
    pos = [r for r in rows if not r["ambiguous"]]
    neg = [r for r in rows if r["ambiguous"]]
    docs = {r.get("source_doc") for r in pos if r.get("source_doc")}
    print(f"\n== {name}: {len(rows)} 条 ==")
    print(f"   正例 {len(pos)} / 反例 {len(neg)}（反例占比 {len(neg)/max(len(rows),1):.1%}）")
    print(f"   覆盖文档 {len(docs)} 个")
    dd = defaultdict(int)
    for r in pos:
        dd[r["difficulty"]] += 1
    print(f"   难度: {dict(dd)}")
    dn = defaultdict(int)
    for r in rows:
        dn[r["domain"]] += 1
    print(f"   分域: {dict(sorted(dn.items()))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # 1. 汇总所有来源（排除 qa_examples 人工样例与 rejected）
    #    幂等设计：以 qa_pool.jsonl 为权威全量池。首次运行从 train+eval 合成并落盘，
    #    之后一律从 pool 读取，避免"读 train 又写 train"导致重跑时数据累积。
    pool_file = QA / "qa_pool.jsonl"
    if pool_file.exists():
        pool = load_jsonl(pool_file)
        print(f"从权威池 qa_pool.jsonl 读取: {len(pool)} 条")
        from_pool = True
    else:
        pool = load_jsonl(QA / "qa_train.jsonl") + load_jsonl(QA / "qa_eval.jsonl")
        print(f"首次运行，从 train+eval 合成全量池: {len(pool)} 条")
        from_pool = False

    # 2. 剔除错标反例
    promoted_q = {norm(p["question"]) for p in PROMOTE_TO_POSITIVE}
    before = len(pool)
    pool = [r for r in pool if norm(r["question"]) not in promoted_q and norm(r["question"]) not in DROP_QUESTIONS]
    print(f"剔除错标反例 {before - len(pool)} 条 -> 转为正例 {len(PROMOTE_TO_POSITIVE)} 条")

    # 3. 并入转正的正例
    pool.extend(PROMOTE_TO_POSITIVE)

    # 4. 并入核实过的新反例
    new_neg = load_jsonl(QA / "negative_candidates.jsonl")
    existing_q = {norm(r["question"]) for r in pool}
    added = 0
    for r in new_neg:
        if norm(r["question"]) not in existing_q:
            pool.append(r)
            existing_q.add(norm(r["question"]))
            added += 1
    print(f"并入新核实反例 {added}/{len(new_neg)} 条")

    # 5. evidence 校验（新增正例也要过闸）
    pool = verify_evidence(pool)

    # 6. 重新分配 id（全局唯一）
    assign_ids(pool)
    print(f"汇总 {len(pool)} 条（正例 {sum(1 for r in pool if not r['ambiguous'])} / "
          f"反例 {sum(1 for r in pool if r['ambiguous'])}）")

    # 7. 分层划分
    splits = stratified_split(pool, args.seed)
    for name in ("train", "dev", "test"):
        report(name, splits[name])

    if args.dry_run:
        print("\n[dry-run] 未写文件")
        return

    # 8. 写盘
    if not from_pool:
        with pool_file.open("w", encoding="utf-8") as f:
            for r in pool:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n已落盘权威全量池 {pool_file.name}: {len(pool)} 条")
    for name in ("train", "dev", "test"):
        p = QA / f"qa_{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in splits[name]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n写入 {p.name}: {len(splits[name])} 条")

    # 9. 归档旧的 eval 划分，避免与新 test 混用
    old = QA / "qa_eval.jsonl"
    if old.exists():
        bak = QA / "_old_qa_eval.jsonl.bak"
        old.rename(bak)
        print(f"旧 qa_eval.jsonl 已重命名为 {bak.name}（避免与新 test 混用）")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
