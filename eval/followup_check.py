from eval.formal_retrieval import BASE,save,dataset,evidence_hit,RAGPipeline
import json
from unittest.mock import patch
from scripts.routing import plan
cases=[
('JW-0175','我想读辅修双学位','那还要另外交学费吗？'),
('TS-0002','我在图书馆借的书过期了','那要罚多少钱？'),
('JX-0036','我今年已经申请了一次临时困难补助','那还能再申请吗？'),
('JX-0033','我想办理家庭经济困难认定','需要什么流程？'),
('JW-0043','机械工程专业要学大学物理实验Ⅰ(1)吗','那这门课多少学分？'),
('JW-0095','我是机械工程专业学生','那要修满多少学分才能毕业？')]
def run():
    rag=RAGPipeline(BASE/'both')
    rag.index.hints=None
    tests={r['id']:r for r in dataset('test')}
    rows=[]
    for i,h,q in cases:
        row=dict(source=i,history=h,question=q)
        for enabled in [False,True]:
            tr={}
            hits=rag.retrieve(q,5,mode='full',strict=True,trace=tr,history=[dict(role='user',content=h)] if enabled else [])
            gold=tests[i]
            row['with_context' if enabled else 'without_context']=evidence_hit([c.text if c.doc==gold['source_doc'] else '' for c in hits],gold['evidence'])
            row['resolved']=tr['resolved']
        rows.append(row)
    save('followups.jsonl',rows)
    print([(r['without_context'],r['with_context']) for r in rows])
if __name__=='__main__':run()

