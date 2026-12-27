"""离线验收及可选的本机 Web 流式问答检查。"""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import kb_manager as kb
from scripts.kb_logger import QALogger
from scripts.rag_pipeline import RAGPipeline


def test_index():
    with TemporaryDirectory() as td:
        path = Path(td)
        with patch.multiple(kb, RAW=path/"raw", CORPUS=path/"corpus",
                            STORE=path/"store", EMBED_CACHE=path/"cache.jsonl"):
            manager = kb.KBManager()
            note = path/"fixture.md"
            for place in ("蓝楼", "红楼"):
                note.write_text(f"校园示例通知。天文社每周三在{place}二层集合，参加活动的同学应当提前完成线上登记。", "utf8")
                manager.add_file(note,"zonghe")
                if place == "蓝楼":
                    rag = RAGPipeline(path/"store")
                else:
                    assert rag.reload_store()==1
                assert place in rag.retrieve("天文社去哪集合？")[0].text
            assert manager.rebuild_index()["n_new_embedded"] == 0
            manager.delete_document("zonghe","fixture")
            assert rag.reload_store()==0 and rag.retrieve("天文社")==[]
    print("PASS add / update / hot reload / cache / delete")


def test_policy():
    rag = RAGPipeline()
    for q, expected in [("现在的学生违纪处分规定适用于谁？","学生违纪处分办法（2025版）"),
                        ("我想换专业，成绩排名有啥门槛？","本科生转专业实施办法"),
                        ("图书馆的书晚还一天扣多少钱？","图书馆违章处理工作规则"),
                        ("挂科后补考还不过要交钱吗","本科生学分制收费管理办法")]:
        hits = rag.retrieve(q,3)
        assert expected in [c.doc for c in hits], q
        assert all(c.status != "失效" for c in hits)
    print("PASS current policies / paraphrases")


def web():
    import json
    from fastapi.testclient import TestClient
    from app.app import create_app
    with TemporaryDirectory() as td:
        logger = QALogger(Path(td)/"qa.jsonl",Path(td)/"kb.jsonl")
        with TestClient(create_app(False,logger)) as student:
            assert student.get("/api/docs").status_code == 404
            assert student.get("/api/logs").status_code == 404
            assert not student.get("/api/info").json()["admin"]
        with TestClient(create_app(True,logger)) as client:
            assert client.get("/").status_code == 200
            assert len(client.get("/api/docs").json()) >= 50
            history = []
            for q in ["现在的学生违纪处分办法适用于哪些学生？","那本科生也算吗？"]:
                with client.stream("POST","/api/ask",headers={"X-NUAA":"web"},
                                   json=dict(question=q,history=history)) as response:
                    events = [json.loads(l) for l in response.iter_lines()]
                assert events[-1].get("done") and events[-1]["timing"]["total"] > 0
                assert any("2025" in ref["doc"] for ref in events[-1]["refs"])
                answer = events[-2]["answer"]
                print(answer)
                history.extend([dict(role="user",content=q),dict(role="assistant",content=answer)])
            assert len(client.get("/api/logs").json()["qa"]) == 2
            print("PASS Web API / streaming / history / citation / logs")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--web-paid",action="store_true")
    args=parser.parse_args()
    test_index()
    test_policy()
    if args.web_paid:
        web()
