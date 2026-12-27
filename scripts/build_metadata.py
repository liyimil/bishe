# -*- coding: utf-8 -*-
"""生成 data/metadata/document_list.csv：从 docs_manifest.json + 已采集文档文件汇总元数据表。

字段：doc_id, title, category, source_url, file_path, chars, publish_date, effective_date, status
publish_date / effective_date 需人工核实后填写（尤其图书馆借阅规则 2015 修订版需确认现行有效性）。

用法：python -X utf8 scripts/build_metadata.py
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "scripts" / "docs_manifest.json"
RAW = ROOT / "data" / "raw_documents"
OUT = ROOT / "data" / "metadata" / "document_list.csv"

STATUS_LABEL = {
    "done": "已采集",
    "pending": "待抓取",
    "campus": "需校内网",
    "manual": "需人工获取",
    "dead": "死链/需其他渠道",
}


def parse_header(text: str) -> dict:
    meta = {}
    for line in text.splitlines()[:6]:
        m = re.match(r"【(标题|来源|采集时间|域)】(.*)", line.strip())
        if m:
            meta[m.group(1)] = m.group(2).strip()
    return meta


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = []
    for i, doc in enumerate(manifest["documents"], 1):
        domain = doc["domain"]
        doc_id = f"{domain[:2].upper()}-{i:03d}"
        # 找已采集的对应txt
        file_path, chars, collect_date = "", 0, ""
        safe = re.sub(r'[\\/:*?"<>|\s]+', "_", doc["title"]).strip("_")[:60]
        txt = RAW / domain / f"{safe}.txt"
        if txt.exists():
            text = txt.read_text(encoding="utf-8")
            header = parse_header(text)
            file_path = str(txt.relative_to(ROOT))
            chars = len(text) - len(text.split("【域】", 1)[-1])
            collect_date = header.get("采集时间", "")
        rows.append({
            "doc_id": doc_id,
            "title": doc["title"],
            "category": domain,
            "source_url": doc.get("url", ""),
            "file_path": file_path,
            "chars": chars,
            "collect_date": collect_date,
            "publish_date": "",   # 人工核实
            "effective_date": "", # 人工核实
            "status": STATUS_LABEL.get(doc.get("status", ""), doc.get("status", "")),
            "notes": doc.get("notes", ""),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已生成 {OUT} ({len(rows)} 条记录)")
    print(f"其中已采集: {sum(1 for r in rows if r['file_path'])} 篇")


if __name__ == "__main__":
    main()
