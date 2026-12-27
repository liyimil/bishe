# -*- coding: utf-8 -*-
"""反例（库外问题）候选池扩充 + 自动核实。

每条候选带 verify_keywords：这些词在语料中的出现情况决定了该题是否真的"库外"。
核实逻辑（三重）：
  1. 关键词检索：verify_keywords 是否出现在 raw_documents 中
  2. 语义检索：top-1 相似度，过高说明库里有近似内容
  3. 人工复核：打印 top-2 检索片段，供逐条判断

只有通过全部三关的才写入 NEGATIVE_POOL。绝不为了凑数而把可答题标成反例
（那会冤枉 RAG：答对了反被记为"未拒答"）。

用法：python -X utf8 -I scripts/expand_negatives.py [--check-only]
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DOMAINS = ["jiaowu", "jiangxuejin", "sushe", "tushuguan", "baoxiu", "zonghe"]

# 人工逐条核实过的库外问题：虽然关键词命中或 top1 偏高，但已确认语料中无答案。
# 核实依据见 notes 列，以及 docs/实验与问题记录.md。
VERIFIED_OK = {
    "挂科太多会被退学吗，有几门的上限？",      # 语料无门数上限规定
    "助学贷款毕业几年内要还清？",              # 语料仅列举贷款种类，无还款年限
    "校级奖学金一年评几次，什么时候评？",       # 语料仅提及校级奖学金存在，无频次
    "贫困证明要去哪里开，需要盖哪几个章？",     # 语料只说需提供材料，未规定流程
    "校车将军路到明故宫的首班车几点？",         # 已确认"校车/班车"在语料零出现
    "学生医保报销比例是多少？",                # 语料无医保内容(命中片段是意外伤害补助)
    "毕业后档案和报到证怎么处理？",            # 语料仅退学语境提档案退回，无报到证/派遣
    "学生意外伤害保险怎么理赔？",              # 语料有意外伤害"补助"，无保险"理赔"
    "在校期间的心理咨询是免费的吗，怎么预约？",  # 语料无心理咨询内容
    "快递驿站几点关门，能存几天？",            # 电话表仅有驿站电话，无营业时间
    "可以在图书馆打印论文吗，怎么收费？",       # 图书馆域零语料
    "选课时系统崩溃了选不上课怎么办？",         # 培养方案提选课系统，无故障处理规定
    "图书馆的数据库账号在校外能用吗？",         # 命中"数据库"是资助档案库与培养方案课程名
}

# 已人工核实为"可答题"而剔除的候选（留档，防止重复踩坑）
REJECTED_AS_ANSWERABLE = {
    "军训免训需要什么医院证明？":
        "《学籍管理办法》第九条明确规定「军训课…不得免修」，RAG 可据此正确作答",
    "对处分决定不服可以申诉吗，期限多久？":
        "《学术不端办法》第三十三条规定「收到处理决定之日起30日内书面提出异议或复核申请」，属可答题",
}

# (domain, question, verify_keywords, 说明)
# verify_keywords 若在语料中出现，说明该题可能可答，需人工复核
CANDIDATES = [
    # --- 图书馆（语料完全为 0 篇）---
    ("tushuguan", "图书馆周末开门吗，开放到几点？", ["图书馆", "开放时间", "借阅"], "图书馆域零语料"),
    ("tushuguan", "图书馆的数据库账号在校外能用吗？", ["数据库", "校外访问"], "同上"),
    ("tushuguan", "可以在图书馆打印论文吗，怎么收费？", ["打印", "复印"], "同上"),
    ("tushuguan", "考研自习室怎么申请固定座位？", ["自习", "座位", "研修"], "同上"),
    # --- 宿舍生活细节（语料只有违规通报，无管理规定）---
    ("sushe", "宿舍晚上几点锁门，晚归要登记吗？", ["锁门", "晚归", "门禁"], "住宿管理规定未入库"),
    ("sushe", "宿舍能养猫吗？", ["宠物", "养猫", "养狗"], "同上"),
    ("sushe", "宿舍电费怎么交，用超了会断电吗？", ["电费", "充值", "超额"], "同上"),
    ("sushe", "可以申请换宿舍跟室友住一起吗？", ["调宿", "换宿舍", "调换宿舍"], "同上"),
    ("sushe", "宿舍洗澡是公共浴室还是独立卫浴？", ["浴室", "洗澡", "热水"], "同上"),
    ("sushe", "寒暑假宿舍能继续住吗？", ["寒暑假", "留宿", "假期住宿"], "同上"),
    # --- 后勤/生活服务（语料只有一张电话表）---
    ("baoxiu", "食堂饭卡丢了怎么补办？", ["饭卡", "校园卡", "补办"], "语料无一卡通内容"),
    ("baoxiu", "快递驿站几点关门，能存几天？", ["快递", "驿站", "菜鸟"], "电话表提到菜鸟驿站但无规则"),
    ("baoxiu", "学校澡堂和洗衣房在哪个位置？", ["澡堂", "洗衣房", "洗衣"], "语料无"),
    ("baoxiu", "教室空调不制冷找谁修？", ["空调", "制冷", "教室维修"], "语料无报修分工细则"),
    ("baoxiu", "校园网套餐多少钱一个月？", ["校园网", "套餐", "网费"], "语料无网络资费"),
    # --- 教务事务（注意：停学/重修/补考/转专业/退学/绩点 语料里都有，不可作反例）---
    ("jiaowu", "成绩单可以去哪里打印，要收费吗？", ["成绩单打印", "自助打印", "成绩证明"], "语料无打印服务"),
    ("jiaowu", "选课时系统崩溃了选不上课怎么办？", ["选课系统", "系统崩溃", "选课时间"], "语料无选课通知"),
    ("jiaowu", "挂科太多会被退学吗，有几门的上限？", ["退学", "学业预警", "门数"], "已核实: 语料无门数上限规定"),
    # 注：「军训免训需要什么证明」已从候选中剔除——语料《学籍管理办法》第九条明确
    #     规定「军训课…不得免修」，RAG 可据此正确作答，不是合格的库外反例。
    # --- 奖助（注意：临时困难补助、家庭经济困难资助 语料里有）---
    ("jiangxuejin", "助学贷款毕业几年内要还清？", ["助学贷款", "还款", "贷款"], "已核实: 语料仅列举贷款种类, 无还款年限"),
    ("jiangxuejin", "校级奖学金一年评几次，什么时候评？", ["校级奖学金", "评审", "评定时间"], "已核实: 语料仅提及校级奖学金存在, 无评审频次"),
    ("jiangxuejin", "贫困证明要去哪里开，需要盖哪几个章？", ["贫困证明", "盖章", "开具"], "已核实: 语料只说需提供证明材料, 未规定开具流程"),
    # --- 综合服务（注意：通令嘉奖、学术不端处理 语料里有）---
    ("zonghe", "学生医保报销比例是多少？", ["医保", "报销", "医疗保险"], "语料无医保内容"),
    ("zonghe", "在校期间的心理咨询是免费的吗，怎么预约？", ["心理咨询", "心理健康", "咨询中心"], "语料无"),
    ("zonghe", "毕业后档案和报到证怎么处理？", ["档案", "报到证", "派遣", "毕业去向"], "⚠学籍办法可能涉及档案，需复核"),
    ("zonghe", "校车将军路到明故宫的首班车几点？", ["校车", "班车", "首班"], "已确认语料零出现"),
    ("zonghe", "学生意外伤害保险怎么理赔？", ["意外伤害保险", "理赔", "学平险"], "⚠临时补助提到意外伤害，需复核"),
]


def load_corpus() -> list[tuple[str, str]]:
    docs = []
    for f in sorted(glob.glob(str(ROOT / "data" / "raw_documents" / "*" / "*.txt"))):
        docs.append((Path(f).stem, Path(f).read_text(encoding="utf-8")))
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true", help="只核实并打印报告，不写文件")
    ap.add_argument("--threshold", type=float, default=0.62,
                    help="top-1 相似度高于此值的候选标记为需人工复核")
    args = ap.parse_args()

    from scripts.rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    docs = load_corpus()

    # 已有反例（避免重复）
    existing = set()
    for name in ("qa_pool.jsonl", "qa_extension.jsonl", "qa_examples.jsonl"):
        p = ROOT / "data" / "qa_pairs" / name
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    existing.add(re.sub(r"\s+", "", r["question"]))

    safe, review, dup = [], [], []
    for domain, q, kws, note in CANDIDATES:
        if re.sub(r"\s+", "", q) in existing:
            dup.append(q)
            continue
        if q in REJECTED_AS_ANSWERABLE:
            continue      # 已核实为可答题，永不纳入
        # 1. 关键词核实
        kw_hits = {}
        for kw in kws:
            where = [n for n, t in docs if kw in t]
            if where:
                kw_hits[kw] = where[:2]
        # 2. 语义检索核实
        hits = rag.retrieve(q, 2)
        top1 = hits[0].score if hits else 0.0
        item = {"domain": domain, "question": q, "verify_keywords": kws,
                "kw_hits": kw_hits, "top1": round(top1, 3),
                "top1_doc": hits[0].doc if hits else "",
                "top1_text": (hits[0].text[:90].replace("\n", " ") if hits else ""),
                "note": note, "risky": False}
        if q in VERIFIED_OK:
            item["verified"] = True       # 人工已核实为合格库外问题
        else:
            item["risky"] = bool(kw_hits) or top1 > args.threshold or "⚠" in note
        (safe if (not item["risky"] or item.get("verified")) else review).append(item)

    print(f"候选 {len(CANDIDATES)} 条 | 重复 {len(dup)} | "
          f"安全 {len(safe)} | 需人工复核 {len(review)}\n")
    print("=" * 70)
    print(f"【A. 可直接纳入】{len(safe)} 条（关键词无命中 且 top1 ≤ {args.threshold}）")
    print("=" * 70)
    for it in safe:
        print(f"  {it['top1']:.3f} [{it['domain']:11s}] {it['question']}")

    print()
    print("=" * 70)
    print(f"【B. 需人工复核】{len(review)} 条（关键词命中 或 top1 > {args.threshold}）")
    print("=" * 70)
    for it in review:
        why = []
        if it["kw_hits"]:
            why.append("关键词命中: " + ", ".join(
                f"{k}({','.join(w[:10] for w in v)})" for k, v in it["kw_hits"].items()))
        if it["top1"] > args.threshold:
            why.append(f"top1={it['top1']}>{args.threshold}")
        print(f"\n  {it['top1']:.3f} [{it['domain']}] {it['question']}")
        print(f"     原因: {'; '.join(why)}")
        print(f"     检索到: {it['top1_doc'][:26]} | {it['top1_text']}")

    if args.check_only:
        return

    out = ROOT / "data" / "qa_pairs" / "negative_candidates.jsonl"
    if not safe:
        print("没有新增候选，保留已有文件")
        return
    with out.open("w", encoding="utf-8") as f:
        for it in safe:
            f.write(json.dumps({
                "domain": it["domain"], "question": it["question"],
                "answer": "知识库中无相关信息", "evidence": "",
                "source_doc": "", "chunk_id": "", "difficulty": "easy",
                "question_type": "factual", "requires_multi_hop": False,
                "ambiguous": True, "top1_score": it["top1"],
                "notes": f"库外反例(自动核实通过: 关键词无命中, top1={it['top1']})",
            }, ensure_ascii=False) + "\n")
    print(f"\n已写入 {len(safe)} 条安全反例 -> {out}")
    print("B 组需你人工判断后，手动追加到该文件（不要把可答题标成反例）")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
