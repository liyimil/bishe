# -*- coding: utf-8 -*-
"""从《研究生手册》PDF 中拆出全校通用制度，逐篇写入 raw_documents。

背景（P0 语料扩充）：
    graduate.nuaa.edu.cn 上有一份 267 页的《研究生手册》PDF（69 个制度）。
    其中大量制度是**全校通用**的（处分、申诉、勤工助学、住宿、收费、医疗、
    户口、门卫、校园秩序、图书馆管理等），本科生同样适用，正好补当前语料空白。
    研究生培养/学位授予等**仅研究生适用**的章节**不**抽取。

用法：
    python -X utf8 scripts/extract_handbook.py            # 下载+抽取
    python -X utf8 scripts/extract_handbook.py --dry-run  # 只打印将抽取的章节/页范围
"""
from __future__ import annotations

import io
import re
import sys
import datetime
from pathlib import Path

from pypdf import PdfReader
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_documents"
SRC_DIR = ROOT / "data" / ".scratch"
PDF_URL = ("http://www.graduate.nuaa.edu.cn/_upload/article/files/77/13/"
           "cfcfb8414286be38ebbd38809677/662b88b3-1ca3-46c6-9f95-77f2c83551c0.pdf")

# (标题, 域, 印刷起始页, 印刷结束页) —— 印刷页 +3 = PDF 页索引（已实测校对）
# 结束页 = 目录中下一篇的起始页 - 1
SECTIONS = [
    ("学生管理规定（研究生手册版）", "zonghe", 161, 166),
    ("学生考试管理规定（研究生手册版）", "jiaowu", 167, 169),
    ("学生警示通告暂行办法（研究生手册版）", "zonghe", 205, 205),
    ("学生违纪处分办法（研究生手册版）", "zonghe", 211, 215),
    ("学生申诉管理办法（研究生手册版）", "zonghe", 216, 219),
    ("学生勤工助学管理办法（研究生手册版）", "jiangxuejin", 220, 224),
    # 注：学生公寓住宿管理暂行规定（57节，印刷233-234）在手册 PDF 里残缺——
    # 标题与「一/二/三」条整页缺失，只剩「四/五」两条（消防/违章电器），故不抽取。
    ("校园秩序管理实施细则（研究生手册版）", "zonghe", 236, 238),
    ("门卫管理规定（研究生手册版）", "zonghe", 239, 239),
    ("学生户口办理须知（研究生手册版）", "zonghe", 240, 241),
    ("学生集体户口使用说明（研究生手册版）", "zonghe", 242, 242),
    ("收费管理暂行办法（研究生手册版）", "jiaowu", 249, 254),
    ("学生医疗卫生管理办法（研究生手册版）", "zonghe", 259, 259),
    ("图书馆管理规则（读者入馆须知·借阅·违章处理）", "tushuguan", 260, 262),
]

PAGE_OFFSET = 3  # 印刷页 -> PDF 页索引偏移


def safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:60]


def clean_pdf_text(text: str) -> str:
    """去 PDF 提取产生的 CJK 字间空格、页码脚注、孤立数字行。"""
    # 中文之间的空格（本 PDF 字体导致逐字带空格）
    text = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", text)
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            lines.append("")
            continue
        # 页码脚注：整行基本是数字/空格（如 "４ ０ ２ ／ 示例学号"）
        if re.fullmatch(r"[\d\s０-９／/\-]+", s) and len(s) < 40:
            continue
        # 孤立的全角数字页眉
        if re.fullmatch(r"[０-９\s]+", s) and len(s) < 20:
            continue
        lines.append(s)
    return "\n".join(lines)


def fetch_pdf() -> bytes:
    req = Request(PDF_URL, headers={"User-Agent": "Mozilla/5.0"})
    return urlopen(req, timeout=90).read()


def extract(reader: PdfReader, dry: bool) -> None:
    today = datetime.date.today().isoformat()
    for title, domain, p_start, p_end in SECTIONS:
        i_start, i_end = p_start + PAGE_OFFSET, p_end + PAGE_OFFSET
        pages = "\n".join(reader.pages[i].extract_text() or "" for i in range(i_start, i_end + 1))
        body = clean_pdf_text(pages)
        n = len(body.strip())
        if dry:
            print(f"  [{domain:12s}] {title[:40]:42s} 印刷{p_start}-{p_end} ({n}字)")
            continue
        out_dir = RAW / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        header = (
            f"【标题】{title}\n"
            f"【来源】{PDF_URL}\n"
            f"【采集时间】{today}\n"
            f"【域】{domain}\n\n"
        )
        (out_dir / f"{safe_name(title)}.txt").write_text(header + body, encoding="utf-8")
        print(f"  ✓ [{domain:12s}] {title[:40]:42s} {n}字 -> {safe_name(title)}.txt")


def main() -> None:
    dry = "--dry-run" in sys.argv
    SRC_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = SRC_DIR / "研究生手册.pdf"
    if not pdf_path.exists() or pdf_path.stat().st_size < 1000:
        print("下载研究生手册 PDF …")
        pdf_path.write_bytes(fetch_pdf())
    reader = PdfReader(str(pdf_path))
    print(f"PDF 共 {len(reader.pages)} 页，抽取 {len(SECTIONS)} 篇：\n")
    extract(reader, dry)
    if not dry:
        print(f"\n完成。原始 PDF 存于 {pdf_path}")
        print("下一步：key 恢复后重建索引（kb_manager.rebuild_index / bulk_ingest）")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

