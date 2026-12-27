"""本地混合检索。训练问句只提供文档级提示，绝不向生成器提供训练答案。"""
import hashlib
import re
import json


import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from scripts.build_vector_db import MODEL, ROOT, embed_texts


def expand(query):
    """将校园口语映射为制度用语，不添加答案、文档名或编号。"""
    forms = [
        ("兼职|打工", "勤工助学 岗位 申请"),
        ("交换生|交换学分", "交流交换学习 学分认定"),
        ("换专业", "转专业"),
        ("挂科", "考试不及格"),
        ("补考.*(没过|不过)", "重新修读 学分学费"),
        ("(书|借阅).*(晚还|逾期|过期|超期|罚|未还|没还)", "外借图书未按期归还 逾期滞纳金"),
        ("(借|借阅).*(几本|多少本|多久|多长|几天)|借期", "书量 册 借期 允许续借次数"),
        ("处分规定|纪律处分", "学生违纪处分办法"),
    ]
    return " ".join([query] + [term for pat, term in forms if re.search(pat, query)])


def build_examples():
    source = ROOT / "data/qa_pairs/qa_train.jsonl"
    examples = [r for r in map(json.loads, source.read_text("utf8").splitlines())
                if r.get("chunk_id") and not r.get("ambiguous")]
    vecs = embed_texts(MODEL, [r["question"] for r in examples])
    np.savez(ROOT / "data/corpus/train_hints.npz", vectors=vecs, model=MODEL,
             docs=[r["source_doc"] for r in examples],
             source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


class HybridIndex:
    def __init__(self, chunks):
        self.docs = np.array([c["doc"] for c in chunks])
        self.expired = np.array([c.get("status") == "失效" for c in chunks], dtype=bool)
        self.lex = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.lex.fit_transform([c.get("search_text",c["text"]) for c in chunks]) if chunks else None
        self.hints = None
        path = ROOT / "data/corpus/train_hints.npz"
        source = ROOT / "data/qa_pairs/qa_train.jsonl"
        if path.exists() and source.exists():
            with np.load(path, allow_pickle=False) as data:
                if str(data["model"]) == MODEL and str(data["source_sha256"]) == hashlib.sha256(source.read_bytes()).hexdigest():
                    self.hints = data["vectors"]
                    self.matches = data["docs"][:, None] == self.docs

    def scores(self, query, qv, vectors, mode="hybrid"):
        dense = vectors @ qv
        lexical = (self.matrix @ self.lex.transform([expand(query)]).T).toarray().ravel()
        if mode == "dense":
            scores = dense
        elif mode == "lexical":
            scores = lexical
        else:
            scores = dense + 1.5 * lexical
            if self.hints is not None and mode == "hybrid":
                prior = np.maximum(self.hints @ qv - 0.55, 0)
                scores += (prior[:, None] * self.matches).max(axis=0)
            scores /= 2.95
        # 当前制度查询排除失效片段，历史查询允许引用并在提示中标明状态。
        if not any(k in query for k in ("旧版", "历史版本", "失效", "旧规", "以前的")):
            scores[self.expired] = -np.inf
        return scores


if __name__ == "__main__":
    build_examples()
