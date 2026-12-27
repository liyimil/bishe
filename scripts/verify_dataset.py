# -*- coding: utf-8 -*-
"""数据集统计与校验：检查 raw_documents 覆盖度 + qa_pairs 格式合法性。

用法：python -X utf8 scripts/verify_dataset.py
"""
import json
import re
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_documents"
QA = ROOT / "data" / "qa_pairs"

REQUIRED_FIELDS = {
    "id", "domain", "question", "answer", "evidence",
    "source_doc", "difficulty", "question_type",
    "requires_multi_hop", "ambiguous",
}
VALID_DOMAINS = {"jiaowu", "jiangxuejin", "sushe", "tushuguan", "baoxiu", "zonghe"}
VALID_DIFFICULTY = {"easy", "medium", "hard"}

def check_documents() -> None:
    print("== 文档库 ==")
    total = 0
    for domain_dir in sorted(RAW.iterdir()):
        if not domain_dir.is_dir():
            continue
        files = list(domain_dir.glob("*.txt"))
        chars = sum(len(f.read_text(encoding="utf-8")) for f in files)
        total += len(files)
        print(f"  {domain_dir.name}: {len(files)} 篇, 共 {chars} 字")
    print(f"  合计 {total} 篇 (目标: 每域10-20篇)")

def check_qa(filename: str) -> None:
    path = QA / filename
    if not path.exists():
        print(f"  [{filename}] 不存在, 跳过")
        return
    rows, errors = [], []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"L{i} JSON解析失败: {e}")
                continue
            missing = REQUIRED_FIELDS - set(row)
            if missing:
                errors.append(f"L{i} [{row.get('id','?')}] 缺字段: {sorted(missing)}")
            if row.get("domain") not in VALID_DOMAINS:
                errors.append(f"L{i} [{row.get('id','?')}] 非法domain: {row.get('domain')}")
            if row.get("difficulty") not in VALID_DIFFICULTY:
                errors.append(f"L{i} [{row.get('id','?')}] 非法difficulty")
            if row.get("ambiguous") and str(row.get("answer", "")).rstrip("。. ").replace("知识库中无相关信息", "") != "":
                errors.append(f"L{i} [{row.get('id','?')}] 反例answer须为'知识库中无相关信息'")
            if not row.get("ambiguous") and not row.get("evidence"):
                errors.append(f"L{i} [{row.get('id','?')}] 正例缺少evidence原文")
            rows.append(row)
    ids = [r["id"] for r in rows]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        errors.append(f"重复id: {dup}")
    print(f"== {filename} ==")
    print(f"  共 {len(rows)} 条")
    print(f"  按域: {dict(Counter(r['domain'] for r in rows))}")
    print(f"  按难度: {dict(Counter(r['difficulty'] for r in rows))}")
    print(f"  反例(幻觉测试): {sum(1 for r in rows if r.get('ambiguous'))} 条 ({len(rows) and 100*sum(1 for r in rows if r.get('ambiguous'))//max(len(rows),1)}%)")
    if errors:
        print(f"  ⚠ {len(errors)} 处问题:")
        for e in errors:
            print(f"    - {e}")
    else:
        print("  ✓ 校验通过")

def check_rejected(filename: str) -> None:
    """qa_rejected.jsonl 是不同 schema（含 reason，无 id），单独统计拒绝原因。"""
    path = QA / filename
    if not path.exists():
        print(f"  [{filename}] 不存在, 跳过")
        return
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    print(f"== {filename}（被三道闸拦下，未入库）==")
    print(f"  共 {len(rows)} 条")
    reasons = Counter(r.get("reason", "?").split("(")[0] for r in rows)
    for reason, n in reasons.most_common():
        print(f"    {reason}: {n}")


def cross_verify_evidence() -> None:
    """独立复核：QA 的 evidence 是否真实存在于其声称的 chunk_id 切片中。

    这是 generate_qa.py 内置校验之外的第二道关（第三方复核），
    确保自动生成的数据集没有把模型转述/编造的文本当作"原文片段"写入。
    只检查带 chunk_id 的正例；反例（ambiguous=true）evidence 为空，跳过。
    """
    print("== evidence 与原文交叉校验 ==")
    chunks_path = ROOT / "data" / "corpus" / "chunks.jsonl"
    if not chunks_path.exists():
        print("  chunks.jsonl 不存在，跳过")
        return
    chunk_map = {}
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            chunk_map[r["chunk_id"]] = re.sub(r"\s+", "", r["text"])

    norm = lambda s: re.sub(r"\s+", "", s or "")
    checked = bad_evidence = bad_chunk = skipped = 0
    # pool 是三份划分的并集，存在时只校验 pool，避免重复计数
    files = ["qa_pool.jsonl"] if (QA / "qa_pool.jsonl").exists() else [
        "qa_train.jsonl", "qa_dev.jsonl", "qa_test.jsonl", "qa_eval.jsonl"]
    files.append("qa_extension.jsonl")
    for filename in files:
        path = QA / filename
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ambiguous"):
                skipped += 1
                continue
            cid, ev = r.get("chunk_id", ""), norm(r.get("evidence", ""))
            if not cid or not ev:
                skipped += 1
                continue
            checked += 1
            if cid not in chunk_map:
                bad_chunk += 1
                print(f"  ⚠ [{r.get('id')}] chunk_id 不存在于语料: {cid}")
            elif ev not in chunk_map[cid]:
                bad_evidence += 1
                print(f"  ⚠ [{r.get('id')}] evidence 非 {cid} 的逐字子串")
    print(f"  校验 {checked} 条正例（跳过 {skipped} 条反例/无引用）")
    if bad_evidence == 0 and bad_chunk == 0 and checked > 0:
        print("  ✓ 全部 evidence 均为源切片逐字子串，chunk_id 全部有效")
    elif checked == 0:
        print("  （无可校验条目）")
    else:
        print(f"  ⚠ 异常: evidence非原文 {bad_evidence} 条, chunk_id失效 {bad_chunk} 条")


def main() -> None:
    check_documents()
    check_qa("qa_examples.jsonl")
    check_qa("qa_train.jsonl")
    check_qa("qa_dev.jsonl")
    check_qa("qa_test.jsonl")
    check_qa("qa_extension.jsonl")
    check_rejected("qa_rejected.jsonl")
    cross_verify_evidence()

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8") if False else None
    main()
