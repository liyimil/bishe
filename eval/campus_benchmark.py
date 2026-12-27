"""Rebuild a tagged evaluation set and compare four local indexes."""
from collections import Counter
import json
import re
from tokenizers import Tokenizer
from eval.build_views import BASE,ROOT,PROFILES
from eval.local_retrieval import dataset
from eval.metrics import evidence_hit
from scripts.build_vector_db import MODEL_DIR
from scripts.chunk_documents import parse_header,normalize_body
from scripts.rag_pipeline import RAGPipeline
from scripts.structure import mask

OUT = ROOT/"eval/results/campus"
OUT.mkdir(exist_ok=True,parents=True)

def save(name,data):
    content = ("\n".join(json.dumps(x,ensure_ascii=False) for x in data)+"\n"
               if name.endswith(".jsonl") else json.dumps(data,ensure_ascii=False,indent=2))
    (OUT/name).write_text(content,"utf8")

def benchmark():
    data = []
    for split in ("train","dev","test","extension"):
        for r in dataset(split):
            positive = bool(r["chunk_id"])
            tags = ["单跳" if not r.get("requires_multi_hop") else "多跳"] if positive else ["库外"]
            if re.search("咋|啥|怎么办|能不能|想问|咱|找谁|啊|呀|多少钱|哪儿|挂科|没还",r["question"]):
                tags.append("口语候选")
            if re.search("旧版|新规|旧规|以前的",r["question"]):
                tags.append("时效候选")
            notes = r.get("notes","")
            source = ("库外反例" if not positive else "自动生成" if "自动生成" in notes else
                      "扩库原文复核" if "扩库" in notes else "原题库其他")
            data.append(dict(r,split=split,tags=tags,origin=source))
    example = next(r for r in data if r["id"]=="TS-0002" and r["split"]=="test")
    extra = [
        dict(id="D1",question="那过期了要交多少钱？",history=[dict(role="user",content="我在图书馆借的书还没还")],
             evidence=example["evidence"],source_doc=example["source_doc"],tags=["口语追问"]),
        dict(id="D2",question="研究生手册里的学生违纪处分办法现在还适用吗？现行规定适用于谁？",
             evidence="本办法适用于南京航空航天大学在籍研究生、本科生。",source_doc="学生违纪处分办法（2025版）",tags=["时效冲突"]),
        dict(id="D3",question="工程图学I（2）的学分数是多少？",evidence="课程名称=工程图学I（2） | 学分数=2.5",
             source_doc="机械工程专业培养方案.pdf",tags=["表格"],fixture="real_pdf"),
        dict(id="D4",question="一等秋季金额是多少？",evidence="金额/秋季=800",source_doc="demo.xlsx",tags=["表格"],fixture="synthetic_xlsx"),
        dict(id="D5",question="Math 对应多少学分？",evidence="Course=Math | Credits=4",source_doc="pages.pdf",tags=["跨页"],fixture="synthetic_pdf")]
    for e in extra:
        data.append(dict(e,split="diagnostic",origin="人工设计的程序测试" if "synthetic" in e.get("fixture","") else "文档衍生诊断"))
    save("benchmark.jsonl",data)
    raw = ROOT/"data/raw_documents"
    tok = Tokenizer.from_file(str(MODEL_DIR/"tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    docs = []
    for p in sorted(raw.glob("*/*.txt")):
        meta,body = parse_header(p.read_text("utf8"))
        body = mask(normalize_body(body))
        docs.append(dict(domain=p.parent.name,title=meta.get("标题",p.stem),chars=len(body),
                         tokens=len(tok.encode(body,add_special_tokens=False).ids)))
    train = [r for r in data if r["split"]=="train" and r["chunk_id"]]
    test = [r for r in data if r["split"]=="test" and r["chunk_id"]]
    stats = dict(files=Counter(p.suffix for p in raw.glob("*/*") if p.is_file()),
                 domain=Counter(d["domain"] for d in docs),tokens=sum(d["tokens"] for d in docs),docs=docs,
                 origin=Counter(r["origin"] for r in data if r["split"]!="diagnostic"),
                 overlap={k:sum(r[k] in {t[k] for t in train} for r in test) for k in ("source_doc","chunk_id")})
    save("corpus.json",stats)
    return data

def run(data):
    extracted = json.loads((OUT/"extraction.json").read_text("utf8"))
    results = []
    for name in PROFILES:
        rag = RAGPipeline(BASE/name)
        for row in data:
            if row["split"] not in ("test","extension","diagnostic"):
                continue
            if row.get("fixture"):
                continue
            trace = {}
            hits = rag.retrieve(row["question"],5,history=row.get("history"),mode="route",strict=True,trace=trace)
            rank = evidence_hit([h.text if h.doc==row["source_doc"] else "" for h in hits],row["evidence"])
            error = ""
            if not row["evidence"]:
                error = "无标准证据"
            elif not rank:
                error = "同文档未覆盖证据" if any(h.doc==row["source_doc"] for h in hits) else "前五无目标文档"
            results.append(dict(profile=name,split=row["split"],id=row["id"],rank=rank,error=error,
                                resolved=trace["resolved"],hits=[h.chunk_id for h in hits],stages=trace["stages"]))
        print(name,len(rag.chunks),flush=True)
    for row in data:
        if row.get("fixture"):
            key = row["fixture"]
            s = "\n".join(extracted["examples"]) if key=="real_pdf" else extracted[key]
            results.append(dict(profile="parser",id=row["id"],split="diagnostic",passed=row["evidence"] in s))
    save("retrieval.jsonl",results)

if __name__=="__main__":
    run(benchmark())
