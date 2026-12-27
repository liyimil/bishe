from pathlib import Path
from collections import Counter
from statistics import mean
from math import comb
import json
from eval.local_retrieval import dataset
from eval.formal_retrieval import OUT
def read(name):
    return [json.loads(l) for l in (OUT/(name+'.jsonl')).read_text('utf8').splitlines()]
def report():
    data=json.loads((OUT/'three_way.json').read_text('utf8'))
    test={r['id']:r for r in dataset('test')}
    assert len(data)==61 and set(data)==set(test)
    lines=['# 校园问答正式对照实验','', '固定原始 52 篇语料和 61 道测试题，所有组关闭训练问句先验。对照使用同一 DeepSeek 模型（deepseek-flash），输出上限 256 token。普通组用固定块、纯向量，增强组用父子块、标题章节前缀、路由、混合召回、领域加权及重排。两组取前五。每题匿名随机顺序评分一次，生成和评分同模型，分数未经独立人工金标准确认。','',
    '## 文档隔离','']
    for name in ('train','dev'):
        old=dataset(name);new=read('split_'+name)
        def shared(rows):return len({r['source_doc'] for r in rows if r['source_doc']}&{r['source_doc'] for r in test.values()})
        assert shared(new)==0
        lines.append(f'- {name} 与测试集同标题文档从 {shared(old)} 篇降至 0 篇，保留 {len(new)} 题，其中有证据 {sum(bool(r["chunk_id"]) for r in new)} 题。')
    lines+=['','同文档样本从训练和开发子集中移出，原数据不变。因保留的可答训练题较少，实验统一关闭先验。题目参与过前期试验，不能视为全新盲测。库外标签按冻结快照处理。','',
    '## 单因素消融','', '相同组合索引上每次只关闭一个模块。52 道有证据题按同文档原文覆盖判定，另 9 题不进入召回分母。无改写组禁用词项扩展和追问补全。正式题均为单轮，追问效果需另测。耗时为本机实测，含并行任务干扰。','',
    '|方案|命中@1|命中@3|Recall@3|命中@5|MRR@5|平均检索 ms|','|---|---:|---:|---:|---:|---:|---:|']
    arms={}
    for a,title in [('full','完整'),('no_rewrite','关闭改写'),('no_hybrid','仅向量召回'),('no_domain','关闭领域加权'),('no_rerank','关闭重排')]:
        rows=read('ablation_'+a)
        assert len(rows)==61
        arms[a]={r['id']:r for r in rows}
        ranks=[r['rank'] for r in rows if r['rank'] is not None]
        n=lambda k:sum(0<x<=k for x in ranks)
        lines.append(f'|{title}|{n(1)}|{n(3)}|{n(3)/52:.2%}|{n(5)}|{mean(1/x if x else 0 for x in ranks):.3f}|{mean(r["ms"] for r in rows):.1f}|')
    assert all(data[i]['enhanced']['trace']['selected']==arms['full'][i]['hits'] for i in data)
    lines+=['','## 生成效果','', '|方案|判幻觉|平均相关性（0–2）|库外拒答 / 9|可答拒答 / 52|平均总时长 s|超过 3 s|前端首字均值 s|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for a,title in [('plain','纯模型'),('rag','普通 RAG'),('enhanced','增强 RAG')]:
        items=[x[a] for x in data.values()]
        refusal=lambda pos:sum(x[a]['refusal'] for i,x in data.items() if bool(test[i]['chunk_id'])==pos)
        first='—' if a=='plain' else '%.2f'%(mean(v['timing']['ttft'] for v in items)/1000)
        h=sum(v['hallucination'] for v in items)
        lines.append(f'|{title}|{h}/61 ({h/61:.2%})|{mean(v["relevance"] for v in items):.2f}|{refusal(False)}|{refusal(True)}|{mean(v["ms"] for v in items)/1000:.2f}|{sum(v["ms"]>3000 for v in items)}|{first}|')
    lines+=['','纯模型为非流式，其余为流式，首字从调用开始到收到首段文本计。四个工作线程并发，不能等价于单用户验收。','']
    for a,b in [('plain','rag'),('plain','enhanced'),('rag','enhanced')]:
        diff=Counter(x[a]['hallucination']-x[b]['hallucination'] for x in data.values())
        n=diff[1]+diff[-1]
        p=min(1,2*sum(comb(n,k) for k in range(min(diff[1],diff[-1])+1))/2**n)
        lines.append(f'- {a} → {b}，幻觉转正常 {diff[1]}，正常转幻觉 {diff[-1]}，双侧精确 McNemar 检验原始 p = {p:.4f}。')
    lines+=['','以上为探索性比较，未校正多重比较。不能仅从少数题的差异断言增强组稳定优于普通组。','', '## 逐题复核清单','', '列出增强组前三未命中、被判幻觉、相关性未满分或应答边界不符的题目。','']
    for i,x in data.items():
        v=x['enhanced'];r=arms['full'][i]['rank']
        if v['hallucination'] or v['relevance']!=2 or bool(v['refusal'])==bool(test[i]['chunk_id']) or (r is not None and not 0<r<=3):
            lines.append(f"### {i}　{test[i]['question']}\n\n参考答案为 {test[i]['answer']}\n\n增强回答为 {v['answer']}\n\n证据名次 {r if r else ('库外' if r is None else '前五未命中')}，相关性 {v['relevance']}，幻觉 {v['hallucination']}，拒答 {v['refusal']}。\n")
    (OUT/'正式实验报告.md').write_text('\n'.join(lines).replace('前端首字','接口首字'),'utf8')
if __name__=='__main__':report()
