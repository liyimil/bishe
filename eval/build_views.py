"""Build isolated retrieval variants without replacing the live store."""
from scripts.build_vector_db import ROOT, MODEL, embed_texts
from scripts.structure import views, PROFILES
from scripts.kb_manager import KBManager
import json
import numpy as np

BASE = ROOT / ".scratch" / "ablation"
def build():
    from unittest.mock import patch
    from scripts import kb_manager
    raw = ROOT / '.scratch/formal_snapshot/raw'
    with patch.object(kb_manager,'RAW',raw if raw.exists() else kb_manager.RAW):
        rows = KBManager()._rechunk_all(500,80)
    for name in PROFILES:
        path = BASE/name
        path.mkdir(exist_ok=True,parents=True)
        chunks = views(rows,name)
        meta = dict(model=MODEL,profile=name,chunks=chunks,count=len(chunks),chunk_size=500,chunk_overlap=80)
        target = path/"meta.json"
        if target.exists() and json.loads(target.read_text("utf8"))==meta and (path/"embeddings.npy").exists():
            continue
        print(name,len(chunks),flush=True)
        vectors = embed_texts(MODEL,[c.get("search_text",c["text"]) for c in chunks])
        np.save(path/"embeddings.npy",vectors)
        target.write_text(json.dumps(meta,ensure_ascii=False),"utf8")
if __name__=="__main__":
    build()

