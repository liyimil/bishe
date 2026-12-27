"""离线回归。真实索引和重排器，模拟模型流，不访问生成 API。"""
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

from fastapi.testclient import TestClient
from scripts.routing import plan
from scripts.rag_pipeline import RAGPipeline
from scripts.kb_logger import QALogger
from app.app import create_app


def fake(client,**kwargs):
    return [Obj(choices=[Obj(delta=Obj(content="模拟回答[1]"))])]


def run():
    history = [dict(role="user",content="国家励志奖学金多少钱？")]
    assert plan("那申请条件呢",history)[:2]==("jiangxuejin","国家励志奖学金多少钱？ 那申请条件呢")
    assert plan("图书馆借书",history)[:2]==("tushuguan","图书馆借书")
    assert plan("宿舍空调坏了")[0]=="baoxiu"
    assert plan("换专业需要什么手续")[0]=="jiaowu"
    assert plan("校内兼职")[0]=="jiangxuejin"
    assert plan("你好")[2] and plan("帮我推荐股票")[2]
    with TemporaryDirectory() as tmp,patch("scripts.rag_pipeline.chat_client",return_value=object()),patch("scripts.rag_pipeline.complete",side_effect=fake):
        log = QALogger(Path(tmp)/"qa",Path(tmp)/"kb")
        with TestClient(create_app(False,log)) as student:
            assert student.get("/api/logs").status_code==404
        with TestClient(create_app(True,log)) as client:
            def ask(q,rank=False,h=None):
                response=client.post("/api/ask",headers={"X-NUAA":"web"},json=dict(question=q,history=h or [],rerank=rank))
                return json.loads(response.text.splitlines()[-1])
            assert ask("你好")["done"]
            assert ask("帮我推荐股票")["refs"]==[]
            res=ask("那申请条件呢",True,history)
            assert res["cited"] and not res["fallback"]
            a=client.get("/api/logs").json()["qa"][0]["trace"]
            assert a["resolved"].startswith("国家励志") and a["cited"]==[1]
            assert a["stages"]["rerank"]>0 and "ce" in a["candidates"][0]
            with patch("scripts.rag_pipeline.rerank",side_effect=FileNotFoundError):
                assert ask("怎么借书",True)["fallback"]
            with patch("scripts.rag_pipeline.complete",side_effect=RuntimeError("sensitive")):
                assert "error" in ask("怎么办理休学")
                last=log.recent_qa(1)[0]
                assert last["trace"]["outcome"]=="error" and "sensitive" not in str(last)
            print("PASS 路由 / 追问 / 话题切换 / 管理权限 / 重排 / 引用追踪 / 回退 / 异常脱敏")


if __name__=="__main__":
    run()

