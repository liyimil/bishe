"""Compare immutable second ratings with stored first ratings. No API calls."""
from pathlib import Path
import csv,hashlib,json,re,random,unicodedata
from statistics import mean
from collections import Counter
from math import comb
def cohen_kappa_score(x,y):
 e=sum(x.count(i)*y.count(i) for i in set(x))/len(x)**2
 return (mean(a==b for a,b in zip(x,y))-e)/(1-e)
root=Path(__file__).resolve().parents[1]
p=root/'eval/results/formal61'
out=p/'独立复评'
file=out/'独立评分锁定.jsonl'
assert hashlib.sha256(file.read_bytes()).hexdigest()==(out/'锁定摘要.txt').read_text('utf8')
records=list(map(json.loads,file.read_text('utf8').splitlines()))
j=json.loads((p/'three_way.json').read_text('utf8'))
assert len(records)==183 and len(j)==61
names={'plain':'纯模型','rag':'普通 RAG','enhanced':'增强 RAG'}
keys=['幻觉','相关性','拒答']
def norm(s):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s))
idx={}
for n in ['flat','both']:
 for x in json.loads((root/'.scratch/ablation'/n/'meta.json').read_text('utf8'))['chunks']:
  idx[x['chunk_id']]=x.get('parent_text',x['text'])
q=list(map(json.loads,(p/'split_test.jsonl').read_text('utf8').splitlines()))
rng=random.Random(61491);rng.shuffle(q)
citation=[]
for i,r in enumerate(q):
 arms=list(j[r['id']]);rng.shuffle(arms)
 for k,arm in enumerate(arms):
  v=j[r['id']][arm];a=records[i*3+k]
  assert (a['题号'],a['回答'],a['匿名位'])==(r['id'],v['answer'],'ABC'[k])
  a['方案']=names[arm]
  a['题型']='可答' if r['chunk_id'] else '库外'
  for key,src in zip(keys,['hallucination','relevance','refusal']):a['DS'+key]=v[src]
  a['分歧']='、'.join(key for key in keys if a[key]!=a['DS'+key])
  cited=sorted(set(map(int,re.findall(r'\[(\d+)\]',v['answer']))))
  a['引文检查']='无引文'
  if cited:
   assert all(1<=n<=len(v['sources']) for n in cited)
   docs=[v['sources'][n-1] for n in cited]
   chunks=[idx[d['id']] for d in docs]
   a['引文检查']='同文档含完整证据' if any(d['doc']==r['source_doc'] and norm(r['evidence']) in norm(s) for d,s in zip(docs,chunks)) else '需语义核对'
   for n,d,s in zip(cited,docs,chunks):
    citation.append(dict(题号=r['id'],方案=names[arm],问题=r['question'],回答=v['answer'],编号=n,引用文档=d['doc'],片段=d['id'],原文=s,标准文档=r['source_doc'],标准证据=r['evidence'],同篇完整覆盖=int(d['doc']==r['source_doc'] and norm(r['evidence']) in norm(s))))
def write(name,items):
 with (out/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
diff=[a for a in records if a['分歧']]
write('逐答评分对照',records);write('分歧清单',diff);write('引用原文核查',citation)
print('diff',len(diff),len(set(a['题号'] for a in diff)))
for arm in list(names.values())+['全部']:
 g=[r for r in records if arm=='全部' or r['方案']==arm]
 print(arm,Counter(r['引文检查'] for r in g))
 for key in keys:
  x=[r[key] for r in g];y=[r['DS'+key] for r in g]
  print(key,sum(x),sum(y),sum(a==b for a,b in zip(x,y)),round(cohen_kappa_score(x,y),3),Counter(zip(x,y)))
print([(r['序号'],r['匿名位'],r['方案'][:1],r['分歧']) for r in diff])
print([(r['序号'],r['匿名位']) for r in records if r['引文检查']=='需语义核对'])

