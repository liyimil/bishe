"""Isolated FastAPI upload and reindex regression. No LLM requests."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from openpyxl import Workbook
from fastapi.testclient import TestClient
from scripts import kb_manager as kb
from scripts.kb_logger import QALogger
from scripts.rag_pipeline import RAGPipeline
from app.app import create_app

def run():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = root/"store"
        with patch.multiple(kb,RAW=root/"raw",CORPUS=root/"corpus",STORE=store,EMBED_CACHE=root/"vec.jsonl"):
            kb.KBManager().rebuild_index()
            rag = RAGPipeline(store)
            with patch("app.app.RAGPipeline",return_value=rag), TestClient(create_app(True,QALogger(root/"qa",root/"ops"))) as client:
                client.headers.update({"X-NUAA":"web"})
                f = root/"exam.xlsx"
                w = Workbook()
                s = w.active
                s.append(["项目","金额","姓名","学号"])
                for i in range(15):
                    s.append([f"测试奖学金{i}",100+i,"测试甲","TEST123456"])
                w.save(f)
                result = client.post("/api/upload",data={"domain":"jiangxuejin"},files={"files":(f.name,f.read_bytes())})
                assert result.json()["count"]==1,result.text
                for p in ("parent","context","both","flat","both"):
                    response = client.post("/api/reindex",json=dict(profile=p))
                    assert response.is_success and client.get("/api/info").json()["profile"]==p
                    assert all(("search_text" in r)==(p in ("both","context")) for r in rag.chunks)
                assert response.json()["n_new_embedded"]==0
                hits = rag.retrieve("测试奖学金5金额",5)
                assert hits and hits[0].parent_id and len(hits)==len(set(h.parent_id for h in hits))
                assert len(hits[0].text)>190 and "《exam》" not in hits[0].text
                assert all(v not in (store/"meta.json").read_text("utf8") for v in ["测试甲","TEST123456"])
                assert kb.KBManager().rebuild_index()["n_new_embedded"]==0
                assert kb.KBManager().profile()=="both"
                print("PASS isolated Excel upload, redaction, four profiles, parent dedup, reload and reuse")
if __name__=="__main__":
    run()
