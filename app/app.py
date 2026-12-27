"""南航智问 · 本机 Web 服务，默认仅监听回环地址。"""
import argparse
import json
import sys
import tempfile
import time
import re
import threading
import webbrowser
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, Form, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.kb_logger import QALogger
from scripts.structure import mask
from scripts.kb_manager import KBManager
from scripts.rag_pipeline import RAGPipeline, is_refusal

WEB = ROOT / "app/web"
DOMAINS = dict(jiaowu="教务", jiangxuejin="奖助", sushe="住宿", tushuguan="图书馆",
               baoxiu="报修", zonghe="综合服务")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1500)
    history: list[Message] = Field(default_factory=list, max_length=6)
    rerank: bool | None = None
    top_k: int = Field(default=5, ge=1, le=10)


class Params(BaseModel):
    profile: Literal["flat","parent","context","both"] | None = None
    size: int = Field(default=500, ge=128, le=510)
    overlap: int = Field(default=80, ge=0, le=200)


class Document(BaseModel):
    domain: str
    title: str


def line(**data):
    return json.dumps(data, ensure_ascii=False) + "\n"


def create_app(admin=True, logger=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost","127.0.0.1","testserver"])
    rag, kb = RAGPipeline(), KBManager()
    log = logger or QALogger()
    lock = threading.Lock()
    rag.retrieve("预热")

    @app.middleware("http")
    async def same_site(req: Request, call_next):
        if req.method != "GET" and req.headers.get("x-nuaa") != "web":
            return JSONResponse({"detail":"请从本机页面操作"}, status_code=403)
        response = await call_next(req)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/api/info")
    def info():
        with lock:
            return dict(admin=admin, domains=DOMAINS, model=rag.chat_model, **kb.kb_stats(),
                        profile=kb.profile(), params=kb._current_params(), mode=rag.mode, engine="LangChain")

    @app.post("/api/ask")
    def ask(q: Query):
        def events():
            timing, trace = {}, {}
            started = time.perf_counter()
            answer, hits = "", []
            q.question = mask(q.question)
            history = [dict(m.model_dump(),content=mask(m.content)) for m in q.history]
            try:
                # 获取一致的索引快照，生成期间允许管理员更新知识库。
                import copy
                with lock:
                    reader = copy.copy(rag)
                if q.rerank is not None:
                    routed = rag.mode in ("route","full")
                    reader.mode = ("full" if routed else "rerank") if q.rerank else ("route" if routed else "hybrid")
                context = " ".join(m["content"] for m in history if m["role"]=="user")
                resolved=q.question
                if history and "请补充你的学生类别" in history[-1]["content"] and len(history)>=2 and re.search("本科|硕士|博士|研究生",q.question):
                    resolved=q.question+" "+history[-2]["content"]
                if re.search("课程学习|课程考核|提前答辩|毕业学分|学分.*毕业",q.question):
                    if not re.search("本科|硕士|博士|研究生|专升本|留学生",context+q.question):
                        answer="请补充你的学生类别（本科生、硕士生或博士生），并说明专业或年级，以便核对适用规定。"
                        timing.update(retrieve=0,total=round((time.perf_counter()-started)*1000,2),generate=0)
                        trace.update(outcome="clarify",stage="done",stages={},intent="clarify",mode=reader.mode)
                        log.record_qa(q.question,answer,[],q.top_k,timing,"local",turns=1+len(history)//2,trace=trace)
                        yield line(answer=answer,done=True,timing=timing,refs=[],cited=False,fallback=False)
                        return
                    if history and re.fullmatch(r"(我(是|读))?(本科生?|硕士生?|博士生?|研究生)[。！]?",q.question):
                        history=history[-2:]
                for answer, hits in reader.ask_stream(resolved, q.top_k, history, timing, trace=trace):
                    yield line(answer=answer)
                used = [c for c in hits if f"[{c.index}]" in answer]
                refused = is_refusal(answer) and not used
                cited = sorted(set(int(x) for x in re.findall(r"\[(\d{1,5})\]",answer)))
                trace.update(stage="done", outcome="refused" if refused else "answered",
                             cited=cited, invalid=[i for i in cited if not 1<=i<=len(hits)])
                if not trace.get("direct"):
                    trace["stages"]["generate"] = timing["generate"]
                log.record_qa(q.question, answer, hits, q.top_k, timing,
                              "local" if trace.get("direct") else rag.chat_model,
                              refused=refused, turns=1+len(history)//2,trace=trace)
                yield line(done=True, timing=timing, refs=[asdict(c) for c in (used or ([] if refused else hits))],
                           cited=bool(used), fallback=bool(trace.get("fallback")))
            except Exception as exc:
                code = getattr(exc,"status_code",None)
                trace.update(outcome="error", error=code or type(exc).__name__)
                timing["total"] = round((time.perf_counter()-started)*1000,2)
                log.record_qa(q.question, answer, hits, q.top_k, timing, rag.chat_model,
                              turns=1+len(history)//2,trace=trace)
                msg = {401:"模型密钥无效，请检查本机配置。",402:"模型账户余额不足。",429:"请求频繁，请稍后再试。"}
                yield line(error=msg.get(code,"暂时无法生成回答，请检查网络和模型配置后重试。"))
        return StreamingResponse(events(), media_type="application/x-ndjson")

    if not admin:
        return app

    @app.get("/api/docs")
    def docs():
        with lock:
            return kb.list_documents()

    @app.get("/api/logs")
    def logs(limit: int=100):
        n = min(max(1,limit),500)
        reports = {}
        for split in ("dev","test"):
            path = ROOT/f"eval/results/upgrade/{split}.json"
            if path.exists():
                try:
                    data = json.loads(path.read_text("utf8"))
                    reports[split] = {k:data[k] for k in ("metrics","n","created")}
                except (ValueError,KeyError):
                    continue
        return dict(qa=log.recent_qa(n)[::-1], ops=log.recent_kb_ops(n)[::-1], stats=log.stats(),
                    reports=reports)

    def rebuild(params, op, details):
        if params.overlap >= params.size:
            raise HTTPException(400, "重叠长度必须小于切片长度")
        result = kb.rebuild_index(params.size, params.overlap, params.profile)
        rag.reload_store()
        log.record_kb_op(op, {**details, **result})
        return result

    @app.post("/api/reindex")
    def reindex(p: Params):
        with lock:
            return rebuild(p,"reindex",{})

    @app.post("/api/upload")
    def upload(files: list[UploadFile], domain: str=Form(), title: str=Form("")):
        if domain not in DOMAINS or any(x in title for x in "\r\n"):
            raise HTTPException(400,"请检查文档分类和标题")
        with lock, tempfile.TemporaryDirectory() as tmp:
            names, failed = [], []
            for f in files:
                name = Path(f.filename or "file").name
                path = Path(tmp)/name
                if path.suffix.lower() not in {".pdf",".xls",".xlsx",".docx",".txt",".md"}:
                    failed.append(name)
                    continue
                try:
                    path.write_bytes(f.file.read())
                    result = kb.add_file_no_index(path, domain, (title.strip() or None) if len(files)==1 else None)
                    names.append(result["title"])
                except Exception:
                    failed.append(name)
            if names:
                size, overlap = kb._current_params()
                rebuild(Params(size=size,overlap=overlap),"upload",dict(domain=domain,titles=names))
            return dict(count=len(names), failed=failed)

    @app.post("/api/delete")
    def delete(doc: Document):
        with lock:
            if not any(d["domain"]==doc.domain and d["title"]==doc.title for d in kb.list_documents()):
                raise HTTPException(404,"文档不存在，请刷新列表")
            result = kb.delete_document(doc.domain,doc.title)
            rag.reload_store()
            log.record_kb_op("delete",doc.model_dump())
            return result
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = create_app(not args.student)
    if not args.no_browser:
        threading.Timer(1.2, webbrowser.open, args=(f"http://127.0.0.1:{args.port}/",)).start()
    uvicorn.run(server, host="127.0.0.1", port=args.port)
