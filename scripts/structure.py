"""Retrieval views. Never put generated prefixes into quoted evidence."""
import re
from scripts.chunk_documents import chunk_body

PROFILES = ("flat", "parent", "context", "both")

def mask(s):
    s = re.sub(r'(?<!\d)(?:\d{17}[\dXx]|1[3-9]\d{9})(?!\d)', '[已脱敏]', s)
    s = re.sub(r'((?:学号|身份证号?|手机号)\s*[：:=]?\s*)[A-Za-z0-9-]{5,20}', r'\1[已脱敏]', s)
    return re.sub(r'((?<!更改)姓名\s*[：:=]\s*)[\u4e00-\u9fff·]{2,12}', r'\1[已脱敏]', s)

def views(rows, profile):
    if profile not in PROFILES:
        raise ValueError("未知切片模式")
    headings = {}
    out = []
    for r in rows:
        key = (r["domain"],r["doc"])
        body = mask(r["text"])
        heading = re.search(r'(?:^|\n)\s*(第[一二三四五六七八九十百\d]+章[^\n。]{0,23}|[一二三四五六七八九十]+、[^\n。]{1,23})',body)
        if heading:
            headings[key] = heading[1].strip()
        section = headings.get(key,"")
        parent = profile in ("parent","both")
        pieces = chunk_body(body,190,32) if parent else [body]
        for i,piece in enumerate(pieces):
            row = dict(r, text=piece, chars=len(piece), section=section)
            if parent:
                row.update(parent_id=r["chunk_id"], parent_text=body, chunk_id=f'{r["chunk_id"]}.{i}')
            if profile in ("context","both"):
                row["search_text"] = f'《{r["doc"]}》{section}\n{piece}'
            out.append(row)
    return out
