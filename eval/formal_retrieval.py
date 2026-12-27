"""Matched, training-prior-free ablations using the original 61 cases."""
from eval.build_views import BASE,ROOT
from eval.local_retrieval import dataset
from eval.metrics import evidence_hit
from scripts.rag_pipeline import RAGPipeline
from unittest.mock import patch
from contextlib import ExitStack
from scripts.routing import plan
import json,re,time
from statistics import mean
OUT=ROOT/'eval/results/formal61'
def save(name,rows):
    (OUT/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),'utf8')
def key(s):
    return re.sub(r'[\W_]+','',s.lower())
def run():
    OUT.mkdir(exist_ok=True,parents=True)
    test=dataset('test')
    docs={key(r['source_doc']) for r in test if r['source_doc']}
    qs={key(r['question']) for r in test}
    chunks={r['chunk_id'] for r in test if r['chunk_id']}
    for split in ('train','dev','test'):
        original=dataset(split)
        keep=[r for r in original if split=='test' or (key(r['source_doc']) not in docs and key(r['question']) not in qs and r['chunk_id'] not in chunks)]
        save('split_'+split+'.jsonl',keep)
        print(split,len(keep),sum(bool(r['chunk_id']) for r in keep),flush=True)
    rag=RAGPipeline(BASE/'both')
    rag.index.hints=None
    rag.retrieve('图书借阅',mode='full',strict=True)
    for arm in ['full','no_rewrite','no_hybrid','no_rerank','no_domain']:
        rows=[]
        with ExitStack() as ctx:
            if arm=='no_rewrite':
                for mod in ['scripts.hybrid','scripts.rag_pipeline']:
                    ctx.enter_context(patch(mod+'.expand',lambda q:q))
                ctx.enter_context(patch('scripts.rag_pipeline.plan',lambda q,h:(plan(q,h)[0],q,plan(q,h)[2])))
            if arm=='no_domain':
                ctx.enter_context(patch('scripts.rag_pipeline.plan',lambda q,h:('general',*plan(q,h)[1:])))
            if arm=='no_hybrid':
                original=rag.index.scores
                ctx.enter_context(patch.object(rag.index,'scores',lambda q,v,m,mode:original(q,v,m,'dense')))
            for r in test:
                trace={}
                start=time.perf_counter()
                hits=rag.retrieve(r['question'],5,mode='route' if arm=='no_rerank' else 'full',strict=True,trace=trace)
                elapsed=round(1000*(time.perf_counter()-start),2)
                rank=evidence_hit([h.text if h.doc==r['source_doc'] else '' for h in hits],r['evidence']) if r['chunk_id'] else None
                rows.append(dict(id=r['id'],rank=rank,ms=elapsed,hits=[h.chunk_id for h in hits],trace=trace))
        save('ablation_'+arm+'.jsonl',rows)
        print(arm,sum(0<(r['rank'] or 0)<=3 for r in rows),flush=True)
if __name__=='__main__':run()
