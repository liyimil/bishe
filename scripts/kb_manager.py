# -*- coding: utf-8 -*-
"""知识库管理：文档上传、解析、删除、索引重建（增量入库）。

对应任务书功能指标第 1 条「知识库管理功能：支持 PDF、Word、Markdown、TXT 等
校园文档上传、解析、文本分片、向量化入库；支持文档删除、更新」。

复用既有管线，不重复造轮子：
    - 解析/切片：scripts.chunk_documents（normalize_body / chunk_body / parse_header）
    - 向量化：scripts.build_vector_db（embed_texts）

落盘结构（与离线管线完全一致，保证 app 与脚本看到同一个库）：
    data/raw_documents/<domain>/<safe_title>.txt   带元数据头的正文
    data/corpus/chunks.jsonl                       全量切片
    data/vector_store/embeddings.npy + meta.json   向量与元数据

重建策略：上传/删除后对**全量**语料重切片，再仅对**新增/变更**的切片调用 embedding
（按模型隔离缓存，以文本哈希为键），避免重复计算。

用法（库）：
    from scripts.kb_manager import KBManager
    kb = KBManager()
    kb.add_file("path/to/x.pdf", domain="jiaowu", title="xxx")
    kb.delete_document("xxx")
    kb.list_documents()
"""
from __future__ import annotations

import datetime
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.chunk_documents import chunk_body, normalize_body, parse_header  # noqa: E402
from scripts.build_vector_db import MODEL, embed_texts  # noqa: E402

RAW = ROOT / "data" / "raw_documents"
CORPUS = ROOT / "data" / "corpus"
STORE = ROOT / "data" / "vector_store"
EMBED_CACHE = STORE / f"embed_cache_{MODEL}.jsonl"

VALID_DOMAINS = {"jiaowu", "jiangxuejin", "sushe", "tushuguan", "baoxiu", "zonghe"}
from scripts.structure import views, mask
from scripts.structured_input import pdf, spreadsheet, table_lines, PRIVATE

SUPPORTED_EXT = {".xls", ".xlsx", ".txt", ".md", ".pdf", ".docx", ".doc"}


def safe_name(title: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:60]


def _chunk_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _extract_to_text(path: Path) -> str:
    """把上传的文件解析成纯文本正文（不含元数据头）。"""
    ext = path.suffix.lower()
    data = path.read_bytes()
    if ext in (".txt", ".md"):
        for enc in ("utf-8", "gbk"):
            try:
                return data.decode(enc)
            except UnicodeDecodeError:
                continue
        return data.decode("utf-8", errors="ignore")
    if ext == ".pdf":
        return pdf(path)
    if ext in (".xls",".xlsx"):
        return spreadsheet(path)
    if ext == ".docx":
        import io
        from docx import Document
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            rows = [[c.text.strip() for c in row.cells] for row in table.rows]
            if rows and PRIVATE.search(" ".join(rows[0])):
                parts.extend(table_lines(rows,"Word 表格")[0])
            else:
                parts.extend(" | ".join(row) for row in rows)
        return "\n".join(parts)
    if ext == ".doc":
        raise ValueError(".doc 旧格式无法直接解析，请用 Word 另存为 .docx 后上传")
    raise ValueError(f"不支持的文件类型: {ext}（支持 {sorted(SUPPORTED_EXT)}）")


class KBManager:
    def __init__(self, embed_model: str | None = None):
        import os
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        self.embed_model = embed_model or os.getenv("EMBEDDING_MODEL", MODEL)
        if self.embed_model != MODEL:
            raise ValueError(f"本地索引仅支持 {MODEL}")
        RAW.mkdir(parents=True, exist_ok=True)
        CORPUS.mkdir(parents=True, exist_ok=True)
        STORE.mkdir(parents=True, exist_ok=True)

    # ---------- 读取 ----------
    def list_documents(self) -> list[dict]:
        """扫描 raw_documents，返回每篇文档的域/标题/字数/切片数/来源。"""
        chunks = self._load_chunks()
        per_doc: dict[tuple[str, str], int] = {}
        for c in chunks:
            per_doc[(c["domain"], c["doc"])] = per_doc.get((c["domain"], c["doc"]), 0) + 1
        docs = []
        for domain_dir in sorted(RAW.iterdir()):
            if not domain_dir.is_dir():
                continue
            for txt in sorted(domain_dir.glob("*.txt")):
                meta, _ = parse_header(txt.read_text(encoding="utf-8"))
                title = meta.get("标题", txt.stem)
                docs.append({
                    "domain": domain_dir.name,
                    "title": title,
                    "file": txt.name,
                    "chars": txt.stat().st_size,
                    "n_chunks": per_doc.get((domain_dir.name, title), 0),
                    "source_url": meta.get("来源", ""),
                    "collect_date": meta.get("采集时间", ""),
                })
        return docs

    def kb_stats(self) -> dict:
        chunks = self._load_chunks()
        domains = {}
        for c in chunks:
            domains[c["domain"]] = domains.get(c["domain"], 0) + 1
        vec = STORE / "embeddings.npy"
        n_vec = 0
        if vec.exists():
            try:
                n_vec = int(np.load(vec).shape[0])
            except Exception:  # noqa: BLE001
                n_vec = 0
        return {
            "n_docs": len({(c["domain"], c["doc"]) for c in chunks}),
            "n_chunks": len(chunks),
            "n_vectors": n_vec,
            "by_domain": domains,
            "embed_model": self.embed_model,
            "synced": n_vec == len(chunks),
        }

    # ---------- 写入 ----------
    def add_file_no_index(self, src_path: str | Path, domain: str,
                          title: str | None = None, source_url: str = "") -> dict:
        """解析并写入 raw_documents，**不**重建索引。

        批量导入时用这个：先把 N 篇都落盘，最后统一 rebuild_index 一次，
        避免每篇都触发一次全量重切片 + 重向量化。
        """
        src = Path(src_path)
        if domain not in VALID_DOMAINS:
            raise ValueError(f"非法域: {domain}（可选 {sorted(VALID_DOMAINS)}）")
        if not src.exists():
            raise FileNotFoundError(src)
        body = mask(_extract_to_text(src))
        if len(body.strip()) < 30:
            raise ValueError(f"解析正文过短（{len(body.strip())}字），可能是扫描件或空文件")
        title = mask((title or src.stem).strip())
        source_url = mask(source_url or ("上传:" + src.name))
        out_dir = RAW / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        header = (
            f"【标题】{title}\n【来源】{source_url or ('上传:' + src.name)}\n"
            f"【采集时间】{datetime.date.today().isoformat()}\n"
            f"【域】{domain}\n\n"
        )
        txt_path = out_dir / f"{safe_name(title)}.txt"
        txt_path.write_text(header + body, encoding="utf-8")
        # 仅保留脱敏文本，避免上传原件绕过脱敏。
        return {"title": title, "domain": domain, "file": txt_path.name,
                "chars": len(body)}

    def add_file(self, src_path: str | Path, domain: str, title: str | None = None,
                 source_url: str = "", chunk_size: int = 500, chunk_overlap: int = 80) -> dict:
        """上传一篇文档：解析->写入 raw_documents->重建索引。返回操作摘要。

        chunk_size / chunk_overlap 透传给 rebuild_index，使前端切片参数对上传生效。
        """
        if not 0 <= chunk_overlap < chunk_size <= 510:
            raise ValueError("要求 0 ≤ 重叠长度 < 切片长度 ≤ 510")
        info = self.add_file_no_index(src_path, domain, title, source_url)
        summary = self.rebuild_index(chunk_size, chunk_overlap)
        return {**info, **summary}

    def delete_document(self, domain: str, title: str) -> dict:
        """删除一篇文档（txt + 同名 pdf/docx）并重建索引。"""
        if domain not in VALID_DOMAINS:
            raise ValueError("非法域")
        out_dir = RAW / domain
        stem = safe_name(title)
        removed = []
        for ext in (".txt", ".pdf", ".docx", ".doc"):
            f = out_dir / f"{stem}{ext}"
            if f.exists():
                f.unlink()
                removed.append(f.name)
        if not removed:
            # 兜底：标题可能含未转义字符，按 【标题】 头匹配
            for txt in out_dir.glob("*.txt"):
                meta, _ = parse_header(txt.read_text(encoding="utf-8"))
                if meta.get("标题") == title:
                    txt.unlink()
                    removed.append(txt.name)
                    for ext in (".pdf", ".docx", ".doc"):
                        sib = txt.with_suffix(ext)
                        if sib.exists():
                            sib.unlink()
                            removed.append(sib.name)
        if not removed:
            raise FileNotFoundError(f"未找到文档: {domain}/{title}")
        summary = self.rebuild_index()
        return {"removed": removed, **summary}

    # ---------- 索引重建 ----------
    def rebuild_index(self, chunk_size: int | None = None, chunk_overlap: int | None = None, profile: str | None = None) -> dict:
        """全量重切片 + 增量向量化（带缓存），原子写入 vector_store。

        chunk_size/overlap 缺省时沿用上次建库参数（记在 meta.json），
        避免删除/上传等操作静默改变切片粒度。
        """
        if chunk_size is None or chunk_overlap is None:
            prev = self._current_params()
            chunk_size = chunk_size if chunk_size is not None else prev[0]
            chunk_overlap = chunk_overlap if chunk_overlap is not None else prev[1]
        if not 0 <= chunk_overlap < chunk_size <= 510:
            raise ValueError("要求 0 ≤ 重叠长度 < 切片长度 ≤ 510")
        profile = profile or self.profile()
        rows = views(self._rechunk_all(chunk_size, chunk_overlap),profile)
        cache = self._load_embed_cache()
        texts, need_idx = [], []
        for i, r in enumerate(rows):
            h = _chunk_hash(r.get("search_text",r["text"]))
            if h in cache:
                continue
            texts.append(r.get("search_text",r["text"]))
            need_idx.append(i)
        new_vecs = {}
        if texts:
            arr = embed_texts(self.embed_model, texts)
            for j, i in enumerate(need_idx):
                new_vecs[i] = arr[j]
            self._append_embed_cache(rows, need_idx, arr)

        # 组装完整矩阵
        dim = None
        if cache:
            dim = len(next(iter(cache.values())))
        matrix = np.zeros((len(rows), dim or 768), dtype=np.float32)
        for i, r in enumerate(rows):
            h = _chunk_hash(r.get("search_text",r["text"]))
            if i in new_vecs:
                v = new_vecs[i]
            else:
                v = np.array(cache[h], dtype=np.float32)
            if dim is None:
                dim = len(v)
                matrix = np.zeros((len(rows), dim), dtype=np.float32)
            matrix[i] = v
        # L2 归一化（缓存里存的已是归一化向量，重复归一化幂等）
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms

        # 先生成所有结果，再逐文件替换，向量化失败时保留原索引。
        meta = {
            "profile": profile,
            "model": self.embed_model,
            "dim": int(matrix.shape[1]),
            "count": len(rows),
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(chunk_overlap),
            "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "chunks": rows,
        }
        chunks_tmp = CORPUS / "chunks.jsonl.tmp"
        meta_tmp = STORE / "meta.json.tmp"
        matrix_tmp = STORE / "embeddings.tmp.npy"
        np.save(matrix_tmp, matrix)
        meta_tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        with chunks_tmp.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        matrix_tmp.replace(STORE / "embeddings.npy")
        meta_tmp.replace(STORE / "meta.json")
        chunks_tmp.replace(CORPUS / "chunks.jsonl")
        return {"n_chunks": len(rows), "n_new_embedded": len(texts),
                "n_cached": len(rows) - len(texts),
                "chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap)}

    def profile(self):
        path = STORE / "meta.json"
        return json.loads(path.read_text("utf8")).get("profile","flat") if path.exists() else "flat"

    def _current_params(self) -> tuple[int, int]:
        """读上次建库用的切片参数；缺失则回落到默认 500/80。"""
        try:
            meta = json.loads((STORE / "meta.json").read_text(encoding="utf-8"))
            return int(meta.get("chunk_size", 500)), int(meta.get("chunk_overlap", 80))
        except Exception:  # noqa: BLE001
            return 500, 80

    def _rechunk_all(self, size: int, overlap: int) -> list[dict]:
        rows = []
        for domain_dir in sorted(RAW.iterdir()):
            if not domain_dir.is_dir():
                continue
            for txt in sorted(domain_dir.glob("*.txt")):
                meta, body = parse_header(txt.read_text(encoding="utf-8"))
                body = normalize_body(body)
                chunks = chunk_body(body, size, overlap)
                doc_title = meta.get("标题", txt.stem)
                for idx, c in enumerate(chunks):
                    rows.append({
                        "chunk_id": f"{domain_dir.name}-{txt.stem[:20]}-{idx:03d}",
                        "doc": doc_title,
                        "domain": domain_dir.name,
                        "source_url": meta.get("来源", ""),
                        # 制度版本/时效元数据（supersedes 机制）：文号 + 状态。
                        # 状态="失效" 表示已被新版替代，检索时降权、提示词标注"已失效"。
                        "doc_no": meta.get("文号", ""),
                        "publish_date": meta.get("发布日期", ""),
                        "effective_date": meta.get("生效日期", ""),
                        "status": meta.get("状态", ""),
                        "chunk_index": idx,
                        "text": c,
                        "chars": len(c),
                    })
        return rows

    def _load_chunks(self) -> list[dict]:
        p = CORPUS / "chunks.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _load_embed_cache(self) -> dict[str, list]:
        cache = {}
        if EMBED_CACHE.exists():
            for line in EMBED_CACHE.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                    cache[o["h"]] = o["v"]
                except (json.JSONDecodeError, KeyError):
                    continue
        return cache

    def _append_embed_cache(self, rows: list[dict], idxs: list[int], arr: np.ndarray) -> None:
        with EMBED_CACHE.open("a", encoding="utf-8") as f:
            for j, i in enumerate(idxs):
                f.write(json.dumps({"h": _chunk_hash(rows[i].get("search_text",rows[i]["text"])),
                                    "v": arr[j].tolist()}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    kb = KBManager()
    print(json.dumps(kb.kb_stats(), ensure_ascii=False, indent=2))
    print(f"文档数: {len(kb.list_documents())}")
