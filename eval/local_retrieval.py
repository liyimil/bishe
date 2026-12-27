"""无 API 调用的开发集消融。用 python -m eval.local_retrieval --sizes 256 384 500。"""
import argparse
import json
from pathlib import Path

import numpy as np

from eval.metrics import evidence_recall_at_k
from scripts.build_vector_db import MODEL, ROOT, embed_texts
from scripts.hybrid import HybridIndex
from scripts.kb_manager import KBManager


def dataset(split):
    return list(map(json.loads, (ROOT / f"data/qa_pairs/qa_{split}.jsonl").read_text("utf8").splitlines()))


def compare(split, sizes):
    rows = [r for r in dataset(split) if r["chunk_id"]]
    queries = embed_texts(MODEL, [r["question"] for r in rows])
    result = []
    for size in sizes:
        chunks = KBManager()._rechunk_all(size, 80)
        store = ROOT / (f".scratch/{size}" if size != 500 else "data/vector_store")
        meta = store / "meta.json"
        cached = json.loads(meta.read_text("utf8")) if meta.exists() else {}
        if cached.get("chunks") == chunks and cached.get("model") == MODEL and (store/"embeddings.npy").exists():
            vectors = np.load(store/"embeddings.npy")
        else:
            vectors = embed_texts(MODEL, [x["text"] for x in chunks])
        idx = HybridIndex(chunks)
        for mode in (["dense", "lexical", "fusion", "hybrid"] if size == 500 else ["hybrid"]):
            ranks, ev = [], []
            for r, v in zip(rows, queries):
                scores = idx.scores(r["question"], v, vectors, mode)
                hits = [chunks[j] for j in np.argsort(-scores) if np.isfinite(scores[j])]
                ranks.append(next((j for j, x in enumerate(hits,1) if x["chunk_id"] == r["chunk_id"]), np.inf))
                ev.append(evidence_recall_at_k([x["text"] for x in hits[:3]],r["evidence"],3))
            rec = dict(split=split, size=size, chunks=len(chunks), mode=mode, n=len(rows), evidence3=np.mean(ev))
            if size == 500:
                rec.update({f"r{k}": np.mean(np.array(ranks)<=k) for k in (1,3,5,10)})
                rec["mrr"] = np.mean(1/np.array(ranks))
            result.append(rec)
            print(json.dumps(rec))
    (ROOT / f"eval/results/local_{split}.json").write_text(json.dumps(result,indent=2),"utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[500])
    args = parser.parse_args()
    compare("dev", args.sizes)
    compare("extension", [500])
