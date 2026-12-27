"""用本地 BGE ONNX 模型构建归一化向量索引。"""
import argparse
import datetime
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "corpus" / "chunks.jsonl"
STORE = ROOT / "data" / "vector_store"
MODEL = "bge-base-zh-v1.5"
MODEL_DIR = ROOT / "data" / "models" / MODEL


@lru_cache(maxsize=1)
def _encoder():
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 6
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(MODEL_DIR / "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed_texts(model: str, texts: list[str]) -> np.ndarray:
    if model != MODEL:
        raise ValueError(f"索引模型 {model} 与本地 {MODEL} 不匹配，请重建索引")
    tokenizer, session = _encoder()
    vectors = []
    for i in range(0, len(texts), 4):
        batch = tokenizer.encode_batch(texts[i:i+4])
        inputs = {name: np.asarray([getattr(t, attr) for t in batch], dtype=np.int64)
                  for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                     ("token_type_ids", "type_ids"))}
        hidden = session.run(None, {x.name: inputs[x.name] for x in session.get_inputs()})[0]
        vectors.append(hidden[:, 0, :].copy())
        if len(texts) > 4 and (i % 40 == 36 or i + 4 >= len(texts)):
            print(f"已向量化 {min(i+4, len(texts))}/{len(texts)}", flush=True)
    arr = np.concatenate(vectors)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)



def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", MODEL))
    args = parser.parse_args()

    rows = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        sys.exit("chunks.jsonl 为空，先运行 chunk_documents.py")
    texts = [r.get("search_text",r["text"]) for r in rows]
    print(f"加载 {len(rows)} 个切片，模型 {args.model}")

    vectors = embed_texts(args.model, texts)
    STORE.mkdir(parents=True, exist_ok=True)
    np.save(STORE / "embeddings.npy", vectors)
    meta = {
        "model": args.model,
        "profile": ("both" if "search_text" in rows[0] else "parent") if "parent_id" in rows[0]
                   else ("context" if "search_text" in rows[0] else "flat"),
        "dim": int(vectors.shape[1]),
        "count": len(rows),
        "built_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "chunks": rows,
    }
    (STORE / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"完成: {STORE / 'embeddings.npy'} shape={vectors.shape}")


if __name__ == "__main__":
    main()
