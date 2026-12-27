# -*- coding: utf-8 -*-
"""后台日志：记录用户提问、检索片段、模型回答、时间戳与耗时。

对应任务书功能指标第 4 条「后台日志功能：记录用户提问、检索片段、模型回答、
提问时间，方便查看访问记录」，同时为性能指标（端到端 ≤3s、检索 ≤500ms）提供埋点。

落盘两个 JSONL 文件（追加写，一行一条，便于 pandas 直接读）：
    data/logs/qa_log.jsonl    每次问答一条
    data/logs/kb_ops.jsonl    知识库增删改一条

设计要点：
    - 日志失败绝不影响问答主流程（全部 try/except 吞掉，打印到 stderr）
    - 检索片段只存 chunk_id + 分数 + 截断预览，不存全文，避免日志膨胀
      （全文可用 chunk_id 回 chunks.jsonl 查）
    - refused 字段由调用方判定，供幻觉率统计直接聚合

用法：
    from scripts.kb_logger import QALogger
    log = QALogger()
    log.record_qa(question="...", answer="...", citations=[...], latency={...})
    log.recent_qa(limit=50)   # -> list[dict]
"""
from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "data" / "logs"
QA_LOG = LOG_DIR / "qa_log.jsonl"
KB_LOG = LOG_DIR / "kb_ops.jsonl"

PREVIEW_CHARS = 120  # 日志中片段预览长度


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # 容忍半行写入
    return rows


def citation_brief(citations) -> list[dict]:
    """Citation -> 日志用的精简结构。"""
    out = []
    for c in citations or []:
        text = (getattr(c, "text", "") or "").replace("\n", " ")
        out.append({
            "chunk_id": getattr(c, "chunk_id", ""),
            "doc": getattr(c, "doc", ""),
            "domain": getattr(c, "domain", ""),
            "chunk_index": getattr(c, "chunk_index", -1),
            "score": round(float(getattr(c, "score", 0.0)), 4),
            "chars": len(getattr(c, "text", "") or ""),
            "preview": text[:PREVIEW_CHARS],
        })
    return out


class QALogger:
    """问答与知识库操作日志。所有方法都不抛异常。"""

    def __init__(self, qa_path: Path = QA_LOG, kb_path: Path = KB_LOG):
        self.qa_path = qa_path
        self.kb_path = kb_path

    def record_qa(
        self,
        question: str,
        answer: str,
        citations=None,
        top_k: int = 0,
        latency_ms: dict | None = None,
        model: str = "",
        session_id: str = "",
        refused: bool = False,
        turns: int = 1,
        trace: dict | None = None,
    ) -> None:
        row = {
            "ts": _now(),
            "session_id": session_id or os.environ.get("BISE_SESSION", "default"),
            "question": question,
            "answer": answer,
            "model": model,
            "top_k": top_k,
            "turns": turns,
            "trace": trace or {},
            "refused": bool(refused),
            "latency_ms": latency_ms or {},
            "retrieved": citation_brief(citations),
        }
        try:
            _append(self.qa_path, row)
        except Exception as e:  # noqa: BLE001
            print(f"[kb_logger] 写问答日志失败: {type(e).__name__}: {e}", file=sys.stderr)

    def record_kb_op(self, op: str, detail: dict) -> None:
        row = {"ts": _now(), "op": op, **detail}
        try:
            _append(self.kb_path, row)
        except Exception as e:  # noqa: BLE001
            print(f"[kb_logger] 写知识库日志失败: {type(e).__name__}: {e}", file=sys.stderr)

    def recent_qa(self, limit: int = 50) -> list[dict]:
        try:
            return _read_jsonl(self.qa_path)[-limit:]
        except Exception:  # noqa: BLE001
            return []

    def recent_kb_ops(self, limit: int = 50) -> list[dict]:
        try:
            return _read_jsonl(self.kb_path)[-limit:]
        except Exception:  # noqa: BLE001
            return []

    def stats(self) -> dict:
        """汇总：总提问数、拒答率、平均/分位耗时（供前端与论文性能章节直接用）。"""
        rows = _read_jsonl(self.qa_path)
        if not rows:
            return {"total": 0}
        total_ms = [r.get("latency_ms", {}).get("total", 0) for r in rows]
        retr_ms = [r.get("latency_ms", {}).get("retrieve", 0) for r in rows]
        total_ms = [t for t in total_ms if t]
        retr_ms = [t for t in retr_ms if t]

        def pct(vals, p):
            if not vals:
                return 0.0
            s = sorted(vals)
            return round(s[min(len(s) - 1, int(len(s) * p))], 1)

        refused = sum(1 for r in rows if r.get("refused"))
        return {
            "total": len(rows),
            "refused": refused,
            "refuse_rate": round(refused / len(rows), 3),
            "total_ms_mean": round(sum(total_ms) / len(total_ms), 1) if total_ms else 0.0,
            "total_ms_p95": pct(total_ms, 0.95),
            "retrieve_ms_mean": round(sum(retr_ms) / len(retr_ms), 1) if retr_ms else 0.0,
            "retrieve_ms_p95": pct(retr_ms, 0.95),
            "multi_turn": sum(1 for r in rows if r.get("turns", 1) > 1),
        }
