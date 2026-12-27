"""61 fixed cases, no train hints. A durable reservation prevents paid retries."""
import argparse
import json
import random
from eval.build_views import BASE, ROOT
from eval.local_retrieval import dataset
from eval.paired_flash import JUDGE
from scripts.chat_provider import complete
from scripts.rag_pipeline import RAGPipeline
from scripts.structure import mask

OUT = ROOT/"eval/results/formal61"
IDS = tuple(r["id"] for r in dataset("test"))
assert len(set(IDS))==len(IDS)==61
RUBRIC = JUDGE.replace("两条","三条").replace('"B":[1,0,0]', '"B":[1,0,0],"C":[0,0,1]')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paid",action="store_true",required=True)
    parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows = {r["id"]:r for r in dataset("test")}
    def load(profile,mode):
        rag = RAGPipeline(BASE/profile, chat_model="deepseek-flash")
        rag.mode = mode
        rag.index.hints = None
        rag.client = rag.client.with_options(max_retries=0,timeout=60)
        rag.retrieve("预热",strict=True)
        return rag
    def request(id_,arm,fn):
        path = OUT/f"{id_}-{arm}.json"
        if path.exists():
            return json.loads(path.read_text("utf8"))
        ticket = path.with_suffix(".attempt")
        with ticket.open("x") as f:
            f.write("one request reserved")
        try:
            result = fn()
        except Exception as e:
            raise RuntimeError(f"{id_} {arm} {type(e).__name__} {getattr(e,'status_code','')}") from None
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),"utf8")
        print(id_,arm,flush=True)
        return result

    answers = {i:{} for i in IDS}
    for name,profile,mode in [("plain","flat","dense"),("rag","flat","dense"),("enhanced","both","full")]:
        if name=="enhanced" and not (BASE/profile/"meta.json").exists():
            print("增强索引待完成，重新执行会跳过已完成的请求")
            return
        rag = load(profile,mode)
        def one(i):
            q = rows[i]["question"]
            def generate():
                if name=="plain":
                    res = rag.ask_llm_only(q)
                    return dict(answer=res.answer,ms=res.latency_ms["total"])
                timing,trace = {},{}
                for answer,hits in rag.ask_stream(q,5,timing=timing,trace=trace):
                    pass
                return dict(answer=answer,ms=timing["total"],timing=timing,trace=trace,
                            sources=[dict(doc=h.doc,id=h.chunk_id,parent=h.parent_id) for h in hits])
            answers[i][name] = request(i,name,generate)
        from concurrent.futures import ThreadPoolExecutor
        one(IDS[0])
        with ThreadPoolExecutor(4) as executor:
            list(executor.map(one,IDS[1:]))
    def grade(i):
        order = list(answers[i])
        random.Random(i).shuffle(order)
        row = rows[i]
        payload = {k:row[k] for k in ("question","answer","source_doc","evidence")}
        payload.update({k:answers[i][a]["answer"] for k,a in zip("ABC",order)})
        def score():
            result = complete(rag.client,model=rag.chat_model,temperature=0,max_tokens=180,
                              response_format={"type":"json_object"},
                              messages=[dict(role="system",content=RUBRIC),
                                        dict(role="user",content=mask(json.dumps(payload,ensure_ascii=False)))])
            return dict(order=order,content=result.choices[0].message.content)
        rating = request(i,"judge",score)
        scores = json.loads(rating["content"])
        for label,arm in zip("ABC",rating["order"]):
            h,r,f = scores[label]
            if h not in (0,1) or r not in (0,1,2) or f not in (0,1):
                raise ValueError("请人工复核评分")
            answers[i][arm].update(hallucination=h,relevance=r,refusal=f)
    grade(IDS[0])
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(grade,IDS[1:]))
    (OUT/"three_way.json").write_text(json.dumps(answers,ensure_ascii=False,indent=2),"utf8")
if __name__=="__main__":
    main()
