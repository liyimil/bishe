"""统一实验入口。默认全程离线，付费评测须显式开启。"""
import argparse
import json
import time
import numpy as np

from scripts.rag_pipeline import RAGPipeline, ROOT
from eval.metrics import evidence_recall_at_k
from eval.local_retrieval import dataset

OUT = ROOT/"eval/results/upgrade"
MODES = ("lexical","dense","fusion","hybrid","route","rerank","full")


def evaluate(rag, split):
    rows = [x for x in dataset(split) if x["chunk_id"]]
    if any(r["chunk_id"] not in {c["chunk_id"] for c in rag.chunks} for r in rows):
        raise ValueError("索引与标注不一致，请校正切片标注后评测")
    for mode in MODES:
        rag.retrieve("预热",mode=mode,strict=True)
        with (OUT/f"{split}_{mode}.jsonl").open("w",encoding="utf8") as f:
            for r in rows:
                tr = {}
                t = time.perf_counter()
                hits = rag.retrieve(r["question"],5,mode=mode,trace=tr,strict=True)
                ms = round((time.perf_counter()-t)*1000,2)
                ids = [h.chunk_id for h in hits]
                result = dict(id=r["id"], question=r["question"], gold=r["chunk_id"],
                    rank=ids.index(r["chunk_id"])+1 if r["chunk_id"] in ids else 0,
                    domain=r["domain"], intent=tr["intent"], ms=ms,
                    doc3=r["source_doc"] in [h.doc for h in hits[:3]],
                    ev3=evidence_recall_at_k([h.text for h in hits],r["evidence"],3),
                    trace=tr)
                f.write(json.dumps(result,ensure_ascii=False)+"\n")
        print(split,mode,"done",flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split",choices=["dev","test","both"],default="both")
    ap.add_argument("--report-only",action="store_true")
    ap.add_argument("--paid",action="store_true",help="另跑成对生成与评审，消耗 API 额度")
    args = ap.parse_args()
    if args.paid and args.report_only:
        ap.error("--report-only 不能与 --paid 同用")
    OUT.mkdir(parents=True,exist_ok=True)
    splits = ["dev","test"] if args.split=="both" else [args.split]
    rag = RAGPipeline()
    if not args.report_only:
        for split in splits:
            evaluate(rag,split)
    from eval.upgrade_report import report
    report(splits,rag,args.paid)


if __name__=="__main__":
    main()

