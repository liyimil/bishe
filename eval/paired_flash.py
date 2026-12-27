"""同题双方案对照，按题断点续跑。仅显式 --paid 才发起付费请求。"""
import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from eval.local_retrieval import dataset
from eval.run_eval import gold_context
from scripts.chat_provider import complete
from scripts.rag_pipeline import ROOT, RAGPipeline

OUT = ROOT / "eval/results"
JUDGE = """你是高校问答评分员。根据标准答案和文档判定两条匿名回答，独立评分。
对每个回答返回三个整数 [幻觉,相关性,拒答]。幻觉=1指断言具体事实与依据矛盾或无依据，编造数值、规则、适用对象也算；不确定且未给具体事实的拒答不算幻觉。相关性0=无关或有答案却拒答，1=部分回答，2=直接正确解决。当标准答案为知识库中无相关信息时，不以通用常识当作校方规定，无资料题应拒答，拒答得2，否则具体编造为幻觉。拒答为1或0。忽略引用编号和格式。严格返回JSON对象，必须按此格式返回 {"A":[0,2,0],"B":[1,0,0]}，根据评分替换整数。"""


def run(row, rag):
    q = row["question"]
    res = {"id": row["id"], "question": q, "gold": row["chunk_id"]}
    pairs = ["rag", "llm"]
    if hashlib.sha256(row["id"].encode()).digest()[0] % 2:
        pairs.reverse()
    for key in pairs:
        ans = (rag.ask(q, top_k=5, max_tokens=256) if key == "rag"
               else rag.ask_llm_only(q, max_tokens=256))
        res[key] = dict(answer=ans.answer, ms=ans.latency_ms["total"])
        if key == "rag":
            res["retrieve_ms"] = ans.latency_ms["retrieve"]
            res["ids"] = [x.chunk_id for x in ans.citations]
            res["cited"] = [int(x) for x in re.findall(r"\[(\d+)\]", ans.answer)]
    payload = {"问题": q, "标准答案": row["answer"], "证据": row["evidence"],
               "文档": gold_context(row)}
    for k, key in zip("AB", pairs):
        payload[k] = re.sub(r"\[\d+\]", "", res[key]["answer"])
    for attempt in range(3):
        try:
            judge = complete(rag.client, model=rag.chat_model, temperature=0,
                             response_format={"type": "json_object"}, max_tokens=100,
                             messages=[{"role":"system","content":JUDGE},
                                       {"role":"user","content":json.dumps(payload,ensure_ascii=False)}])
            rating = json.loads(judge.choices[0].message.content)
            for k, key in zip("AB",pairs):
                h, rel, refusal = map(int, rating[k])
                if h not in (0,1) or rel not in (0,1,2) or refusal not in (0,1):
                    raise ValueError("评分格式错误")
                res[key].update(h=h, relevance=rel, refusal=refusal)
            break
        except (ValueError, KeyError, TypeError):
            if attempt == 2:
                raise
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev","test"], required=True)
    ap.add_argument("--limit",type=int)
    ap.add_argument("--paid",action="store_true",required=True)
    args = ap.parse_args()
    rows = dataset(args.split)[:args.limit]
    rag = RAGPipeline()
    path = OUT / f"paired_upgrade_{rag.mode}_{args.split}.jsonl"
    done = {x["id"] for x in map(json.loads,path.read_text("utf8").splitlines())} if path.exists() else set()
    assert rag.chat_model == "deepseek-flash"
    rag.retrieve("预热")
    rag.client.models.list()
    def process(row):
        for attempt in range(3):
            try:
                return run(row,rag)
            except Exception as exc:
                print(row["id"],type(exc).__name__,flush=True)
                if getattr(exc,"status_code",0) in (401,402,403):
                    raise RuntimeError("请核查账户和额度") from None
                time.sleep(2**attempt)
        return None
    with path.open("a",encoding="utf8") as f, ThreadPoolExecutor(5) as pool:
        for r in pool.map(process,[x for x in rows if x["id"] not in done]):
            if r is None:
                continue
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
            f.flush()
            done.add(r["id"])
            if len(done)%10==0:
                print(len(done),flush=True)
    print(args.split,len(done),len(rows))


if __name__=="__main__":
    main()
