# -*- coding: utf-8 -*-
"""文档切片脚本：读取 data/raw_documents/<domain>/*.txt，按段落感知策略切片。

策略（消融实验的 baseline 参数）：
    --size 500     目标切片长度（字符）
    --overlap 80   相邻切片重叠（字符）

切片规则：
    1. 优先按段落（\n\n 或 \n）聚合，尽量不切断条款/段落；
    2. 单段超过 max_size 时按句号/分号等切分，仍超长则硬切；
    3. overlap 取上一片末尾字符，前缀到下一片（保持句子完整时优先取整句）。

输出：data/corpus/chunks.jsonl
    每行: {chunk_id, doc, domain, source_url, chunk_index, text, chars}

用法：
    python -X utf8 scripts/chunk_documents.py --size 500 --overlap 80
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_documents"
OUT_DIR = ROOT / "data" / "corpus"

SENT_END = "。！？；!?;、"


def parse_header(text: str) -> tuple[dict, str]:
    """拆出文件头部元数据块与正文。"""
    meta = {}
    lines = text.split("\n")
    body_start = 0
    for i, line in enumerate(lines[:12]):
        m = re.match(r"【(标题|来源|采集时间|域|文号|发布日期|生效日期|状态)】(.*)", line.strip())
        if m:
            meta[m.group(1)] = m.group(2).strip()
            body_start = i + 1
    # 跳过头部后的空行
    while body_start < len(lines) and not lines[body_start].strip():
        body_start += 1
    return meta, "\n".join(lines[body_start:])


def split_long_paragraph(para: str, max_size: int) -> list[str]:
    """超长段落先按句子切，仍超长硬切。"""
    if len(para) <= max_size:
        return [para]
    sentences, buf = [], ""
    for ch in para:
        buf += ch
        if ch in SENT_END and len(buf) >= max_size * 0.5:
            sentences.append(buf)
            buf = ""
    if buf:
        sentences.append(buf)
    parts = []
    for s in sentences:
        if len(s) <= max_size:
            parts.append(s)
        else:
            # 硬切时优先回退到最近的句读，避免切在顿号/词中间
            start = 0
            while start < len(s):
                end = min(start + max_size, len(s))
                if end < len(s):
                    cut = max(s.rfind(ch, start, end) for ch in SENT_END)
                    if cut > start + max_size * 0.6:
                        end = cut + 1
                parts.append(s[start:end])
                start = end
    return parts


def normalize_body(body: str) -> str:
    """合并PDF提取产生的句中断行：仅当上一行以中文结尾（非句读/数字/竖线）且下一行以中文开头时拼接，
    表格数字行不受影响。"""
    TERMINAL = "。！？；：:）】》”\"|0123456789"
    STRUCT = re.compile(r"^(第[一二三四五六七八九十百\d]+[条章]|附件|[（(][一二三四五六七八九十\d]+[)）]|附\s*录)")
    # 手册 PDF 页码含 NUL 与交错数字，不能只删 NUL 留下伪数字。
    body = re.sub(r"(?:\x00[0-9]){2,}", "", body).replace("\x00", "")
    lines = body.split("\n")
    out: list[str] = []
    buf = ""
    for line in lines:
        s = line.strip()
        if not s:
            if buf:
                out.append(buf)
                buf = ""
            continue
        if not buf:
            buf = s
        elif STRUCT.match(s) or len(buf) <= 20 and buf[-1] not in TERMINAL:
            # 结构行（第X条/章、附件）或短标题行，不与前文拼接
            out.append(buf)
            buf = s
        elif buf[-1] not in TERMINAL and _is_cjk(buf[-1]) and _is_cjk(s[0]):
            buf += s
        else:
            out.append(buf)
            buf = s
    if buf:
        out.append(buf)
    return "\n".join(out)


def _is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def chunk_body(body: str, max_size: int, overlap: int) -> list[str]:
    """段落感知切片 + 末尾重叠。"""
    if not 0 <= overlap < max_size:
        raise ValueError("重叠长度应大于等于零且小于切片长度")
    # 归一化段落：按换行切，去空段
    paras = [p.strip() for p in body.split("\n") if p.strip()]
    # 展开超长段落
    units: list[str] = []
    for p in paras:
        units.extend(split_long_paragraph(p, max_size))

    chunks: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + len(u) + 1 > max_size:
            chunks.append(cur)
            # 下一片以重叠前缀开头：从 cur 末尾取 overlap 字符（尽量对齐到句读）
            tail = cur[-overlap:] if overlap else ""
            m = re.search(r"[。！？；]", tail)
            if m:
                tail = tail[m.end():]  # 从上一个句读后开始，保持句子完整
            cur = (tail + u)[-max_size:]
        else:
            cur = f"{cur}{u}" if not cur else f"{cur}\n{u}"
    if cur:
        chunks.append(cur)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=80)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "chunks.jsonl"
    total, per_doc = 0, []
    with out.open("w", encoding="utf-8") as f:
        for domain_dir in sorted(RAW.iterdir()):
            if not domain_dir.is_dir():
                continue
            for txt in sorted(domain_dir.glob("*.txt")):
                meta, body = parse_header(txt.read_text(encoding="utf-8"))
                body = normalize_body(body)
                chunks = chunk_body(body, args.size, args.overlap)
                doc_title = meta.get("标题", txt.stem)
                for idx, c in enumerate(chunks):
                    row = {
                        "chunk_id": f"{domain_dir.name}-{txt.stem[:20]}-{idx:03d}",
                        "doc": doc_title,
                        "domain": domain_dir.name,
                        "source_url": meta.get("来源", ""),
                        "chunk_index": idx,
                        "text": c,
                        "chars": len(c),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += len(chunks)
                per_doc.append((doc_title, len(chunks)))

    print(f"切片完成: {total} 个切片 -> {out}")
    print(f"参数: size={args.size}, overlap={args.overlap}")
    for doc, n in per_doc:
        print(f"  {doc}: {n} 片")


if __name__ == "__main__":
    main()
