# -*- coding: utf-8 -*-
"""整理用户上传到 data/ 的正式制度文件：识别 -> 解析 -> 写入 raw_documents（带版本元数据）。

用户从 SSO 后下载的文件用 UUID 命名，散落在 data/ 根目录。本脚本按已知映射
（标题/域/文号）逐篇解析并落库，同时处理「处分办法 2025 新版替换研究生手册旧版」的
supersedes 关系（旧版标 失效）。

用法：
    python -X utf8 scripts/organize_uploads.py            # 正式整理
    python -X utf8 scripts/organize_uploads.py --dry-run  # 只预览
"""
from __future__ import annotations

import io
import re
import sys
import datetime
from pathlib import Path

from pypdf import PdfReader
from docx import Document

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw_documents"
TODAY = datetime.date.today().isoformat()

# (原文件名, 标题, 域, 文号)
UPLOADS = [
    ("3e5264c0-6963-493b-a594-0f45290cc4e0.pdf",
     "本科毕业设计（论文）工作管理办法（修订）", "jiaowu", "校教字〔2023〕64号"),
    ("7afe4876-0ff1-4276-a0a1-6f68939a4bd7.pdf",
     "本科课程考核管理办法", "jiaowu", "校教字〔2023〕65号"),
    ("ae375448-d6f6-42ca-85db-898e45c36dda.pdf",
     "本科生评优评奖工作实施办法", "jiangxuejin", "校学字〔2024〕3号"),
    ("ce5c6bdf-63b0-45d7-aff8-f9dc58d01305.pdf",
     "学生违纪处分办法（2025版）", "zonghe", "校学字〔2025〕5号"),
    ("311f2be2-1aa3-4b18-8907-022c98a6a289.pdf",
     "学生选课操作手册（新教务系统）", "jiaowu", ""),
    ("155cb588-1bac-49b6-a92b-1dab568f1413.docx",
     "意愿值选课说明", "jiaowu", ""),
]

# supersedes：新版入库后，把旧版标为失效（不删除，历史问题仍可查）
SUPERSEDE = {
    "学生违纪处分办法（2025版）": (
        "学生违纪处分办法（研究生手册版）", "校学字〔2017〕8号"),
}


def safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:60]


def clean_pdf_text(text: str) -> str:
    text = re.sub(r"(?<=[一-鿿])\s+(?=[一-鿿])", "", text)
    text = re.sub(r"(?<=[一-鿿])\s+(?=[0-9])", "", text)   # 中-数字
    text = re.sub(r"(?<=[0-9])\s+(?=[一-鿿])", "", text)   # 数字-中
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            lines.append("")
            continue
        # 页码脚注「— 1 —」「— 2 —」等
        if re.fullmatch(r"—\s*\d+\s*—", s):
            continue
        lines.append(s)
    return "\n".join(lines)


def extract(path: Path) -> str:
    ext = path.suffix.lower()
    data = path.read_bytes()
    if ext == ".pdf":
        r = PdfReader(io.BytesIO(data))
        return clean_pdf_text("\n".join((p.extract_text() or "") for p in r.pages))
    if ext == ".docx":
        d = Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    raise ValueError(f"不支持: {ext}")


def write_doc(title: str, domain: str, doc_no: str, status: str,
              source: str, body: str) -> Path:
    out_dir = RAW / domain
    out_dir.mkdir(parents=True, exist_ok=True)
    header = f"【标题】{title}\n"
    if doc_no:
        header += f"【文号】{doc_no}\n"
    if status:
        header += f"【状态】{status}\n"
    header += f"【来源】{source}\n【采集时间】{TODAY}\n【域】{domain}\n\n"
    p = out_dir / f"{safe_name(title)}.txt"
    p.write_text(header + body, encoding="utf-8")
    return p


def main() -> None:
    dry = "--dry-run" in sys.argv
    for fname, title, domain, doc_no in UPLOADS:
        src = DATA / fname
        if not src.exists():
            print(f"  ✗ 缺失 {fname}")
            continue
        body = extract(src)
        n = len(body.strip())
        if dry:
            print(f"  [{domain:12s}] {title[:40]:42s} {n}字 文号={doc_no or '-'}")
            continue
        p = write_doc(title, domain, doc_no, "现行", f"上传:{fname}", body)
        print(f"  ✓ [{domain:12s}] {title[:40]:42s} {n}字 -> {p.name}")

    # supersedes：旧版标失效
    if dry:
        for new_title, (old_title, old_no) in SUPERSEDE.items():
            print(f"  [dry] 将标失效: {old_title}（被 {new_title} 替代）")
        return
    for new_title, (old_title, old_no) in SUPERSEDE.items():
        old = RAW / "zonghe" / f"{safe_name(old_title)}.txt"
        if not old.exists():
            print(f"  ⚠ 旧版未找到: {old_title}")
            continue
        text = old.read_text(encoding="utf-8")
        if "【状态】失效" in text:
            print(f"  · 旧版已是失效: {old_title}")
            continue
        # 在【标题】后补【文号】【状态】
        lines = text.split("\n")
        out = []
        for ln in lines:
            out.append(ln)
            if ln.startswith("【标题】"):
                if old_no:
                    out.append(f"【文号】{old_no}")
                out.append("【状态】失效")
        old.write_text("\n".join(out), encoding="utf-8")
        print(f"  ✓ 标失效: {old_title}（被 {new_title} 替代）")

    print("\n完成。提示：向量库尚未重建，元数据待 rebuild 后生效。")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
