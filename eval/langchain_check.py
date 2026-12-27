"""本地验收，复查真实检索、模拟同步/流式生成的一致性。不访问生成服务。"""
from unittest.mock import patch
from types import SimpleNamespace as Obj
from eval.local_retrieval import dataset
from scripts.rag_pipeline import RAGPipeline
import json
from pathlib import Path


def run():
    rag = RAGPipeline()
    rag.mode = "route"
    for split in ("dev", "test"):
        rows = dataset(split)
        for r in rows:
            question = r["question"]
            tr = {}
            a = rag.retrieve(question,trace=tr)
            b = rag._rank(question)
            assert tr["engine"] == "LangChain"
            assert [x.chunk_id for x in a] == [x.chunk_id for x in b]
        print(split, len(rows), "matched")

    requests = []
    def fake(client, **kw):
        requests.append(kw)
        if kw.get("stream"):
            return [Obj(choices=[Obj(delta=Obj(content=x))]) for x in ["回答","[1]"]]
        return Obj(choices=[Obj(message=Obj(content="回答[1]"))])

    history = [dict(role="user",content="怎么申请国家奖学金？"),dict(role="assistant",content="请查看通知。")]
    question = "那申请条件呢？"
    with patch("scripts.rag_pipeline.chat_client",return_value=object()), patch("scripts.rag_pipeline.complete",side_effect=fake):
        assert rag.ask("推荐股票").refused and not requests
        result = rag.ask(question,history=history,max_tokens=100)
        trace, timing = {}, {}
        events = list(rag.ask_stream(question,5,history,timing,100,trace))
        assert events[0][0]=="回答" and events[-1][0]==result.answer=="回答[1]"
        assert requests[0]["messages"]==requests[1]["messages"]
        assert requests[0]["messages"][1:3]==history
        assert requests[0]["max_tokens"]==requests[1]["max_tokens"]==100
        assert trace["selected"]==result.trace["selected"] and trace["engine"]=="LangChain"
        assert trace["intent"]=="jiangxuejin" and "国家奖学金" in trace["resolved"]
        assert timing["ttft"]<=timing["total"]
    print("PASS local / streamed deltas / synchronous generation / history / citations / timing")


if __name__=="__main__":
    run()

