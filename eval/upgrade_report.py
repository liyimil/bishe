"""按同一组 gold 片段核验实验，生成可追溯的报告。"""
from datetime import datetime
import hashlib
import json
import subprocess
import sys
import numpy as np
from eval.upgrade import OUT, MODES, dataset
from eval.summarize_paired import summary
from scripts.build_vector_db import ROOT

NAMES = dict(lexical="TF-IDF", dense="BGE 向量", fusion="双路融合", hybrid="原混合检索",
             route="混合 + 意图路由", rerank="混合 + 重排", full="混合 + 路由 + 重排")


def report(splits,rag,paid=False):
    for split in splits:
        rows = [r for r in dataset(split) if r["chunk_id"]]
        header = "开发集" if split=="dev" else "测试集"
        lines = [f"# 校园问答系统 · {header}消融实验","",
                 f"共 {len(dataset(split))} 题，其中 {len(rows)} 道有标注片段的问题参与检索评测。每组先预热，再串行检索。",
                 "","|方案|命中数@3|Recall@1|Recall@3|MRR@5|文档@3|证据@3|中位 ms|P95 ms|",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        metrics = {}
        missed = {}
        for mode in MODES:
            records = list(map(json.loads,(OUT/f"{split}_{mode}.jsonl").read_text("utf8").splitlines()))
            if [(r["id"],r["gold"],r["question"]) for r in records] != [(r["id"],r["chunk_id"],r["question"]) for r in rows]:
                raise ValueError(f"{mode} 样本不一致或未完成")
            ranks = np.array([r["rank"] or np.inf for r in records])
            p50,p95 = np.percentile([r["ms"] for r in records],[50,95])
            m = dict(hits=int(sum(ranks<=3)),r1=np.mean(ranks==1),r3=np.mean(ranks<=3),
                     mrr5=np.mean(1/ranks),doc3=np.mean([r["doc3"] for r in records]),
                     ev3=np.nanmean([r["ev3"] for r in records]),p50=p50,p95=p95)
            metrics[mode] = m
            missed[mode] = {r["id"] for r in records if not 1<=r["rank"]<=3}
            lines.append(f"|{NAMES[mode]}|{m['hits']}|{m['r1']:.2%}|{m['r3']:.2%}|{m['mrr5']:.4f}|{m['doc3']:.2%}|{m['ev3']:.2%}|{p50:.1f}|{p95:.1f}|")
        tagged = [r for r in records if r["intent"]!="general"]
        correct = sum(r["intent"]==r["domain"] for r in tagged)
        lines += ["","## 误差分析","",f"规则给出具体业务域的题目有 {len(tagged)} 道，其中 {correct} 道与数据集领域标签一致。其余题目保留全库检索。"]
        for mode in ["route","rerank","full"]:
            def diff(a,b):
                return "、".join(sorted(missed[a]-missed[b])) or "无"
            lines += ["",f"- {NAMES[mode]}相对原混合检索新增命中 {diff('hybrid',mode)}，丢失 {diff(mode,'hybrid')}。"]
        lines += ["", "## 多轮改写功能检查", "",
                  "以下为手工构造的功能样例，与上表的单轮测试集分开统计。检查检索输入与业务域，不评价生成答案。", "",
                  "|上轮问题|当前问题|实际检索输入|预期处理|结果|", "|---|---|---|---|---|"]
        for prev,q,inherit,domain in [
            ("国家励志奖学金多少钱？","那申请条件呢",True,"jiangxuejin"),
            ("本科生在图书馆可以借几本书？","那多久要还？",True,"tushuguan"),
            ("挂科了怎么办","那补考呢",True,"jiaowu"),
            ("宿舍楼几点关门","图书馆借书",False,"tushuguan"),
            ("校内兼职怎么找","空调坏了",False,"baoxiu"),
            ("申请助学金","你好",False,"greeting")]:
            tr = {}
            rag.retrieve(q,history=[dict(role="user",content=prev)],mode="route",trace=tr)
            ok = (tr["resolved"]==((prev+" " if inherit else "")+q) and tr["intent"]==domain)
            lines.append(f"|{prev}|{q}|{tr['resolved']}|{'继承' if inherit else '切换'}|{'通过' if ok else '待检查'}|")
        lines += ["","## 实验设置与边界","",
            "每题一个目标片段，Recall@3 为前三条命中目标片段的题目比例。MRR@5 在前五条未命中时计零。文档和证据分别按来源文件、标注证据文本匹配。耗时包括本地编码和排序，不含生成。",
            "词项检索沿用原口语词扩展。双路融合为向量和词项加权，原混合检索再加入训练问句的文档先验。路由对匹配域加 0.035，不过滤其他领域。重排对前六条使用 BGE-reranker-base INT8，输入上限 192 tokens，原分加 0.16 × sigmoid(logit)，返回五条。长片段尾部可能被截断。",
            "数据为单轮提问，不能推断多轮改写质量。人工构造的追问单独做功能回归。数据库外问题只在生成评测中参与拒答统计。",
            "","## 生成与引用",""]
        payload = dict(split=split,n=len(rows),metrics=metrics,mode=rag.mode,
                       created=datetime.now().isoformat(timespec="seconds"),
                       index_sha256=hashlib.sha256((rag.store_dir/"meta.json").read_bytes()).hexdigest())
        if paid:
            subprocess.run([sys.executable,"-m","eval.paired_flash","--split",split,"--paid"],check=True,cwd=ROOT)
            path = OUT.parent/f"paired_upgrade_{rag.mode}_{split}.jsonl"
            lines.append(f"当前生成评测方案为 {NAMES[rag.mode]}，模型为 {rag.chat_model}。")
        else:
            path = OUT.parent/f"paired_final_{split}.jsonl"
            lines.append("本轮未调用生成 API。下列数据来自升级前的配对评测，仅供对照，不能作为新版本的生成结果。")
        if path.exists():
            a = summary(split,path)
            payload["generation"] = dict(source=path.name, historical=not paid,summary=a)
            lines += ["",f"- 样本 {a['n']} 题，自动评审幻觉率为 RAG {a['rag']['h']/a['n']:.2%}、纯模型 {a['llm']['h']/a['n']:.2%}，相关性均分分别为 {a['rag']['relevance']:.2f}、{a['llm']['relevance']:.2f}（满分 2）。",
                      f"- 库外拒答 {a['neg_refused']}/{a['negative']}，有答案误拒 {len(a['false_refusal'])}/{a['positive']}，引文覆盖标注证据 {int(a['refs_cover_gold'])}/{a['positive']}，无效引用 {a['invalid_refs']} 处。自动评审需要人工抽查。"]
        (OUT/f"{split}.md").write_text("\n".join(lines)+"\n","utf8")
        (OUT/f"{split}.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),"utf8")
        print(OUT/f"{split}.md")

