# -*- coding: utf-8 -*-
"""批量导入：把一个文件夹里的文档一次性入库，自动识别业务域。

用途（对应 P0 语料扩充的四条路径）：
    1. 校园网/VPN 下采集到的教务处文件
    2. 辅导员/学院教务给的《学生手册》电子版（PDF/Word）
    3. 浏览器手动复制保存的图书馆规章（txt/md）
    4. 后勤、公寓、奖助学金的办事资料

设计：
    - **一条命令**：把文件丢进 data/inbox/，跑本脚本即可全部入库
    - 自动按文件名/内容关键词推断业务域，推断不出的标 `unknown` 让你确认
    - 自动去重：同一 (domain, title) 已存在则跳过
    - 全部导入后**只重建一次索引**，避免每篇都触发一次全量重算
    - 支持 PDF/docx/doc/txt/md；PDF 为扫描件（无文字层）会明确报错，需先 OCR

用法：
    python -X utf8 -I scripts/bulk_ingest.py                  # 导入 data/inbox 下全部文件
    python -X utf8 -I scripts/bulk_ingest.py --dir D:/下载/学生手册
    python -X utf8 -I scripts/bulk_ingest.py --dry-run        # 只看会怎么归类，不入库
    python -X utf8 -I scripts/bulk_ingest.py --domain tushuguan   # 强制指定域（整批同域时用）
"""
from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

INBOX = ROOT / "data" / "inbox"
RAW = ROOT / "data" / "raw_documents"
SUPPORTED = {".pdf", ".docx", ".doc", ".txt", ".md"}

DOMAIN_NAMES = {"jiaowu": "教务", "jiangxuejin": "奖助", "sushe": "宿舍",
                "tushuguan": "图书馆", "baoxiu": "报修", "zonghe": "综合服务"}

# 域推断关键词（按文件名优先，其次正文前 500 字）。顺序即优先级。
DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("tushuguan", ("图书", "借阅", "借书", "图书馆", "研修间", "研讨室", "自习室",
                   "馆藏", "期刊", "数据库访问", "还书")),
    ("sushe", ("宿舍", "住宿", "公寓", "寝室", "调宿", "床位", "违规电器",
               "晚归", "门禁", "文明寝室")),
    ("baoxiu", ("报修", "维修", "后勤", "水电", "服务热线", "班车", "校车",
                "物业", "保洁", "绿化", "驿站", "食堂")),
    ("jiangxuejin", ("奖学金", "助学金", "奖助", "资助", "困难补助", "助学贷款",
                     "勤工助学", "励志", "国家奖", "学费减免", "绿色通道",
                     "临时困难", "评优评奖")),
    ("jiaowu", ("学籍", "选课", "培养方案", "课程", "考试", "成绩", "学分", "绩点",
                "转专业", "毕业", "学位", "答辩", "毕业设计", "重修", "补考",
                "教学计划", "教务", "学术不端", "学位论文", "招生", "培养")),
    ("zonghe", ("处分", "违纪", "申诉", "学生手册", "管理规定", "户口", "嘉奖",
                "通令", "医保", "档案", "请假", "学生证", "校规", "行为准则",
                "警示", "出国", "出境")),
]


def infer_domain(filename: str, head_text: str = "") -> tuple[str, str]:
    """推断业务域，返回 (domain, 依据)。推断不出返回 ('unknown', ...)。"""
    hay = filename + " " + head_text[:600]
    for domain, kws in DOMAIN_RULES:
        for kw in kws:
            if kw in hay:
                where = "文件名" if kw in filename else "正文"
                return domain, f"{where}含「{kw}」"
    return "unknown", "无匹配关键词"


def safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:60]


def title_from(path: Path) -> str:
    """从文件名推断标题：去掉扩展名和常见前缀编号。"""
    stem = path.stem
    stem = re.sub(r"^\d{4}[-_.]?\d{0,2}[-_.]?\d{0,2}\s*[-_．.]?\s*", "", stem)  # 日期前缀
    stem = re.sub(r"^(附件\d*|附录|final|副本|新建)\s*[-_．.:：]?\s*", "", stem, flags=re.I)
    return stem.strip() or path.stem


def read_head(path: Path, n: int = 600) -> str:
    """读正文开头若干字用于域推断（不解析全文，省时）。"""
    ext = path.suffix.lower()
    try:
        if ext in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="ignore")[:n]
        if ext == ".pdf":
            import io
            from pypdf import PdfReader
            r = PdfReader(io.BytesIO(path.read_bytes()))
            return "".join((p.extract_text() or "") for p in r.pages[:2])[:n]
        if ext == ".docx":
            import io
            from docx import Document
            d = Document(io.BytesIO(path.read_bytes()))
            return "\n".join(p.text for p in d.paragraphs[:20])[:n]
    except Exception:  # noqa: BLE001
        return ""
    return ""


def existing_titles() -> set[tuple[str, str]]:
    """已入库的 (domain, title) 集合，用于去重。"""
    out = set()
    for f in RAW.glob("*/*.txt"):
        head = f.read_text(encoding="utf-8", errors="ignore")[:200]
        m = re.search(r"【标题】(.*)", head)
        if m:
            out.add((f.parent.name, m.group(1).strip()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(INBOX), help="待导入文件所在目录")
    ap.add_argument("--domain", default="", help="强制指定业务域（留空则自动推断）")
    ap.add_argument("--dry-run", action="store_true", help="只预览归类，不入库")
    ap.add_argument("--chunk-size", type=int, default=0, help="0=沿用当前索引参数")
    ap.add_argument("--chunk-overlap", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.dir)
    if not src.exists():
        src.mkdir(parents=True, exist_ok=True)
        print(f"已创建收件目录：{src}")
        print(f"把待导入的 PDF/Word/txt/md 丢进这个目录，再重跑本脚本即可。")
        return

    files = sorted(p for p in src.iterdir()
                   if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not files:
        print(f"{src} 下没有可导入的文件（支持 {sorted(SUPPORTED)}）")
        print("提示：把文件放进该目录后重跑；扫描件 PDF 需先做 OCR。")
        return

    have = existing_titles()
    plan: list[dict] = []
    print(f"扫描到 {len(files)} 个文件\n")
    print(f"{'域':10s} {'推断依据':22s} 标题")
    print("-" * 78)
    for f in files:
        head = read_head(f)
        if args.domain:
            domain, why = args.domain, "命令行指定"
        else:
            domain, why = infer_domain(f.name, head)
        title = title_from(f)
        dup = (domain, title) in have
        plan.append({"path": f, "domain": domain, "title": title,
                     "why": why, "dup": dup, "head": head})
        mark = "  [已存在,将跳过]" if dup else ("  [需指定域!]" if domain == "unknown" else "")
        dn = DOMAIN_NAMES.get(domain, domain)
        print(f"{dn:9s} {why[:20]:22s} {title[:34]}{mark}")

    todo = [p for p in plan if not p["dup"] and p["domain"] != "unknown"]
    unknown = [p for p in plan if p["domain"] == "unknown"]
    print(f"\n将导入 {len(todo)} 篇 | 跳过已存在 {sum(1 for p in plan if p['dup'])} 篇"
          f" | 域未识别 {len(unknown)} 篇")
    if unknown:
        print("\n以下文件无法自动判断业务域，请用 --domain 指定，或重命名文件名加上关键词：")
        for p in unknown:
            print(f"  - {p['path'].name}")
        print(f"\n可选域：{', '.join(f'{k}({v})' for k, v in DOMAIN_NAMES.items())}")
        print("例：python -X utf8 -I scripts/bulk_ingest.py --domain tushuguan")

    if args.dry_run:
        print("\n[dry-run] 未入库")
        return
    if not todo:
        print("\n没有可导入的新文件")
        return

    from scripts.kb_manager import KBManager
    from scripts.kb_logger import QALogger
    kb = KBManager()
    logger = QALogger()
    ok, fail = [], []
    for p in todo:
        try:
            # 逐篇解析落盘，但先不重建索引（下面统一重建一次）
            kb.add_file_no_index(p["path"], p["domain"], p["title"])
            ok.append(p)
            print(f"  ✓ {p['title'][:38]}")
        except Exception as e:  # noqa: BLE001
            fail.append((p, f"{type(e).__name__}: {e}"))
            print(f"  ✗ {p['title'][:38]}: {type(e).__name__}: {str(e)[:60]}")

    if ok:
        print("\n统一重建索引…")
        kw = {}
        if args.chunk_size:
            kw["chunk_size"] = args.chunk_size
        if args.chunk_overlap:
            kw["chunk_overlap"] = args.chunk_overlap
        res = kb.rebuild_index(**kw)
        logger.record_kb_op("bulk_ingest", {
            "n_files": len(ok), "titles": [p["title"] for p in ok],
            "n_chunks": res["n_chunks"], "new_embedded": res["n_new_embedded"],
            "cached": res["n_cached"], "ts": datetime.date.today().isoformat(),
        })
        s = kb.kb_stats()
        print(f"  切片 {res['n_chunks']}（新增向量 {res['n_new_embedded']}，"
              f"缓存 {res['n_cached']}）")
        print(f"\n当前知识库：{s['n_docs']} 篇 / {s['n_chunks']} 切片"
              f"（任务书目标 ≥50 篇：{s['n_docs']}/50）")
        print("分域：" + "、".join(f"{DOMAIN_NAMES.get(k,k)} {v}片"
                                 for k, v in sorted(s["by_domain"].items())))
    if fail:
        print(f"\n失败 {len(fail)} 篇：")
        for p, msg in fail:
            print(f"  - {p['path'].name}: {msg}")
    print("\n提示：入库后建议重跑 python -X utf8 -I scripts/generate_qa.py "
          "为新语料补 QA（新域尤其需要，如图书馆）。")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
