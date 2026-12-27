"""离线汇总配对实验，拒答用原始文本判定，保留模型原始判分。"""
import json
from math import comb
import numpy as np
from eval.local_retrieval import dataset
from eval.metrics import evidence_recall_at_k
from scripts.build_vector_db import CHUNKS, ROOT
from scripts.rag_pipeline import is_refusal

OUT = ROOT / "eval/results"


def summary(split, path=None):
    data = list(map(json.loads,(path or OUT / f"paired_final_{split}.jsonl").read_text("utf8").splitlines()))
    ref = {x["id"]:x for x in dataset(split)}
    c = {x["chunk_id"]:x for x in map(json.loads,CHUNKS.read_text("utf8").splitlines())}
    assert len(data)==len(ref) and {x["id"] for x in data}==ref.keys()
    assert all(x["gold"]==ref[x["id"]]["chunk_id"] and x["question"]==ref[x["id"]]["question"] for x in data)
    pos = [x for x in data if x["gold"]]
    neg = [x for x in data if not x["gold"]]
    ranks = [x["ids"].index(x["gold"])+1 if x["gold"] in x["ids"] else np.inf for x in pos]
    def times(values):
        return [round(float(v),2) for v in np.percentile(values,[50,95,100])]
    def cited(x):
        return [x["ids"][i-1] for i in x["cited"] if 1<=i<=len(x["ids"])]
    def ev(x,ids):
        return evidence_recall_at_k([c[i]["text"] for i in ids],ref[x["id"]]["evidence"],len(ids))
    wins = sum(x["llm"]["h"]>x["rag"]["h"] for x in data)
    losses = sum(x["llm"]["h"]<x["rag"]["h"] for x in data)
    n = wins+losses
    res=dict(n=len(data),positive=len(pos),negative=len(neg),
             r3_hits=sum(r<=3 for r in ranks),mrr5=np.mean(1/np.array(ranks)),
             doc3_hits=sum(ref[x["id"]]["source_doc"] in [c[i]["doc"] for i in x["ids"][:3]] for x in pos),
             ev3_hits=sum(ev(x,x["ids"][:3]) for x in pos),
             neg_refused=sum(is_refusal(x["rag"]["answer"]) for x in neg),
             false_refusal=[x["id"] for x in pos if is_refusal(x["rag"]["answer"]) and not cited(x)],
             partial=[x["id"] for x in pos if is_refusal(x["rag"]["answer"]) and cited(x)],
             with_refs=sum(bool(cited(x)) for x in pos),
             refs_cover_gold=sum(ev(x,cited(x)) for x in pos),
             invalid_refs=sum(len(x["cited"])-len(cited(x)) for x in data),
             expired_hits=sum(c[i].get("status")=="失效" for x in data for i in x["ids"]),
             retrieval_ms=times([x["retrieve_ms"] for x in data]),
             discordant=[wins,losses],
             mcnemar_p=min(1,2*sum(comb(n,i) for i in range(min(wins,losses)+1))/2**n))
    for k in ["rag","llm"]:
        res[k]=dict(h=sum(x[k]["h"] for x in data),pos_h=sum(x[k]["h"] for x in pos),
                    relevance=np.mean([x[k]["relevance"] for x in data]),
                    total_ms=times([x[k]["ms"] for x in data]))
    return res


if __name__=="__main__":
    results = {s:summary(s) for s in ("dev","test")}
    print(results)
    (OUT/"paired_summary.json").write_text(json.dumps(results,indent=2),"utf8")
