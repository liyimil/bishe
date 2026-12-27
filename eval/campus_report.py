"""Render only observed data, never call a model."""
from collections import Counter
from statistics import mean
from eval.campus_benchmark import OUT,BASE,PROFILES
import json

def read(p):
    return json.loads(p.read_text("utf8"))

def lines(name):
    return list(map(json.loads,(OUT/name).read_text("utf8").splitlines()))

def render():
    rows = lines("benchmark.jsonl")
    res = lines("retrieval.jsonl")
    stats = read(OUT/"corpus.json")
    ext = read(OUT/"extraction.json")
    cases = read(OUT/"three_way.json")
    test = {r["id"]:r for r in rows if r["split"]=="test"}
    labels = dict(flat="固定分块",parent="父子分块",context="标题章节增强",both="父子与标题章节增强")
    text = []
    add = text.append
    def counts(c):
        return "、".join(f"{k} {v}" for k,v in c.items())
    add("# 校园问答实验记录\n")
    add("## 语料与题集\n")
    add(f"按规范化文本计 {len(stats['docs'])} 篇，正文共 {stats['tokens']:,} 个 BGE Token，按篇编码，排除特殊符号和切片重叠。原始知识库目录内有 {counts(stats['files'])}。同名附件不重复计篇。业务域代码及篇数为 {counts(stats['domain'])}。\n")
    add("|划分|题数|有证据|库外|口语候选|\n|---|---:|---:|---:|---:|")
    for split in ("train","dev","test","extension"):
        group = [r for r in rows if r["split"]==split]
        n = sum(bool(r["evidence"]) for r in group)
        add(f'|{split}|{len(group)}|{n}|{len(group)-n}|{sum("口语候选" in r["tags"] for r in group)}|')
    add(f"\n原题库来源按已有备注归类，{counts(stats['origin'])}。口语标签由关键词筛选。未将这些题视为真实咨询记录或双人复核样本。测试集有 {stats['overlap']['source_doc']} 题与训练集同文档，{stats['overlap']['chunk_id']} 题同原始片段，不能据此推断对全新文档的泛化表现。\n")
    add("## 本地检索消融\n")
    add("所有组固定使用 bge-base-zh-v1.5、相同的意图路由与混合检索，沿用本机已有训练提示配置，关闭重排。父块上限 500 字，重叠上限 80 字，子块 190/32。标题与最近识别的章节仅加入检索文本。按父块去重回填。命中要求同标题且去空白后包含完整证据，库外题不进分母。MRR@5 为首个命中名次倒数的均值，未命中计零。\n")
    add("|集合|模式|向量数|有证据题|Recall@1|Recall@3|Recall@5|MRR@5|\n|---|---|---:|---:|---:|---:|---:|---:|")
    for split in ["test","extension"]:
        for p in PROFILES:
            group = [r for r in res if r["profile"]==p and r["split"]==split and r["error"]!="无标准证据"]
            ranks = [r["rank"] for r in group]
            rates = "|".join(f"{mean(0<x<=k for x in ranks):.1%}" for k in (1,3,5))
            count = read(BASE/p/"meta.json")["count"]
            add(f'|{split}|{labels[p]}|{count}|{len(group)}|{rates}|{mean(1/x if x else 0 for x in ranks):.3f}|')
    add("\n### 哪些题改变了前五命中结果\n")
    for split in ("test","extension"):
        ranks = {(r["profile"],r["id"]):r["rank"] for r in res if r["split"]==split}
        for row in rows:
            if row["split"]!=split or not row["evidence"]:
                continue
            old,new = [ranks[p,row["id"]] for p in ("flat","both")]
            if bool(old)!=bool(new):
                before = f"第 {old} 位命中" if old else "前五未命中"
                after = f"第 {new} 位命中" if new else "前五未命中"
                add(f'- {row["id"]}　{row["question"]}　固定分块{before}，组合模式{after}。')
    add("\n### 失败与诊断\n")
    for p in PROFILES:
        misses = [r for r in res if r["profile"]==p and r["split"]=="test" and r["error"] not in ("","无标准证据")]
        add(f"- {labels[p]}在测试集漏检 {len(misses)} 题，{counts(Counter(r['error'] for r in misses)) or '全部命中'}。")
    add("\n以上只描述检索结果，不能直接归咎于解析或生成。以下 5 个诊断用例独立于正式分数。\n")
    for r in res:
        if r["split"]=="diagnostic" and r["profile"] in ("parser","both"):
            q = next(x for x in rows if x["id"]==r["id"] and x["split"]=="diagnostic")
            outcome = ("通过" if r["passed"] else "未通过") if "passed" in r else ("第 "+str(r["rank"])+" 位命中" if r["rank"] else "前五未命中")
            add(f'- {q["tags"][0]}　{q["question"]}　{outcome}')
    add(f'\n真实《{ext["real_pdf"]}》提取 {ext["real_table_rows"]} 行表格记录，抽查工程图学条目。合并表头 Excel 和跨页 PDF 为合成文件。只验证指定字段，不代表整表准确率。时效用例只检验既有资料检索。\n')
    add("## 三题生成对照\n")
    add("题目在生成前选定。三组使用 deepseek-flash，普通 RAG 用固定块和纯向量检索，增强组叠加父子分块、标题章节、路由、混合检索和本地重排。两组均取前五。每题由同一模型按打乱的顺序一次评分。相关性 0–2，越高越好。幻觉和拒答列 1 表示被判定发生。库外合理拒答可得 2 分。样本量小，同模型评分有偏差，仅用于检查流程。\n")
    add("|方法|平均相关性|判为幻觉|判为拒答|\n|---|---:|---:|---:|")
    for arm,label in [("plain","纯模型"),("rag","普通 RAG"),("enhanced","增强 RAG")]:
        samples = [case[arm] for case in cases.values()]
        add(f'|{label}|{mean(a["relevance"] for a in samples):.2f}|{sum(a["hallucination"] for a in samples)}/{len(samples)}|{sum(a["refusal"] for a in samples)}/{len(samples)}|')
    add("")
    for id_,case in cases.items():
        add(f'### {id_}　{test[id_]["question"]}\n')
        add("参考答案为 "+test[id_]["answer"]+"\n")
        add("|方法|回答|相关性|幻觉|拒答|端到端 ms|\n|---|---|---:|---:|---:|---:|")
        for key,label in [("plain","纯模型"),("rag","普通 RAG"),("enhanced","增强 RAG")]:
            a = case[key]
            answer = a["answer"].replace("|","／").replace("\n"," ")
            add(f'|{label}|{answer}|{a["relevance"]}|{a["hallucination"]}|{a["refusal"]}|{a["ms"]:.0f}|')
        add("")
    add("### 流式调用耗时样本（毫秒）\n")
    add("|题号|方法|路由与改写|召回|重排|首字|生成|总计|\n|---|---|---:|---:|---:|---:|---:|---:|")
    for id_,case in cases.items():
        for key in ("rag","enhanced"):
            a = case[key]
            t,s = a["timing"],a["trace"]["stages"]
            add(f'|{id_}|{key}|{s["route"]}|{s["recall"]}|{s.get("rerank","—")}|{t["ttft"]}|{t["generate"]}|{t["total"]}|')
    add("\n首字从请求开始计，与阶段耗时重叠。纯模型使用非流式接口。调用时机器负载不固定，不据此承诺线上时延。")
    (OUT/"实验报告.md").write_text("\n".join(text)+"\n","utf8")
if __name__=="__main__":
    render()
