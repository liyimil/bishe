# -*- coding: utf-8 -*-
"""切片质量检查：长度分布、重叠有效性、边界完整性、样本抽检。

用法：python -X utf8 scripts/check_chunks.py [--samples 3]
"""
import argparse
import json
import sys
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "corpus" / "chunks.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()

    rows = [json.loads(line) for line in CHUNKS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        print("chunks.jsonl 为空，先运行 chunk_documents.py")
        return

    # 1. 总量与长度分布
    lengths = [r["chars"] for r in rows]
    print(f"== 总量 ==")
    print(f"  切片总数: {len(rows)}, 覆盖文档: {len({r['doc'] for r in rows})}")
    print(f"== 长度(字符) ==")
    print(f"  min={min(lengths)} max={max(lengths)} mean={statistics.mean(lengths):.0f} median={statistics.median(lengths)}")
    buckets = {"<100": 0, "100-300": 0, "300-500": 0, "500-600": 0, ">600": 0}
    for l in lengths:
        if l < 100: buckets["<100"] += 1
        elif l < 300: buckets["100-300"] += 1
        elif l <= 500: buckets["300-500"] += 1
        elif l <= 600: buckets["500-600"] += 1
        else: buckets[">600"] += 1
    print(f"  分布: {buckets}")

    # 2. 按域统计
    by_domain = defaultdict(int)
    for r in rows:
        by_domain[r["domain"]] += 1
    print(f"== 按域 ==")
    for d, n in sorted(by_domain.items()):
        print(f"  {d}: {n} 片")

    # 3. 重叠有效性检查：测量同文档相邻切片的实际重叠
    print(f"== 重叠检查(目标80字符, 整句边界可无重叠) ==")
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[(r["doc"], r["domain"])].append(r)
    bad = 0
    TERM = "。！？；：:）】》0123456789|"
    for (doc, _), chunks in by_doc.items():
        chunks.sort(key=lambda r: r["chunk_index"])
        for a, b in zip(chunks, chunks[1:]):
            best = 0
            for L in range(min(150, len(a["text"]), len(b["text"])), 0, -1):
                if a["text"].endswith(b["text"][:L]):
                    best = L
                    break
            a_end = a["text"].rstrip()[-1] in TERM
            if best < 20 and not a_end:
                bad += 1
                print(f"  ⚠ [{doc}] 片{a['chunk_index']}→{b['chunk_index']} 重叠{best}字符且句中截断")
    pairs = sum(len(v) - 1 for v in by_doc.values())
    print(f"  相邻切片对: {pairs}, 真正异常(句中截断且无重叠): {bad} (其余为整句边界, 属正常)")

    # 4. 边界完整性：切片是否以句读结尾/以完整内容开头
    print(f"== 边界 ==")
    no_end = [r["chunk_id"] for r in rows if r["text"].rstrip()[-1] not in "。！？；:：)）》0123456789."]
    print(f"  非句读结尾的切片: {len(no_end)} / {len(rows)}  {no_end[:5]}")

    # 5. 样本抽检
    print(f"== 样本(前{args.samples}片) ==")
    for r in rows[:args.samples]:
        print(f"--- {r['chunk_id']} ({r['chars']}字) ---")
        print(r["text"][:300])
        print()


if __name__ == "__main__":
    main()
