"""Freeze pre-extension corpus, verify source-derived tables and import supplemental extracts."""
from pathlib import Path
import json,shutil,hashlib
from openpyxl import Workbook
from scripts.structured_input import spreadsheet
from scripts.kb_manager import KBManager,RAW,STORE,ROOT,CORPUS
from scripts.rag_pipeline import RAGPipeline
D=ROOT/'data/campus_supplement'
D.mkdir(exist_ok=True)
url='https://aao.nuaa.edu.cn/2026/1208/c8222a419893/page.htm'
def sheet(name,columns,rows):
    w=Workbook();s=w.active;s.title=name
    s.append([name]);s.merge_cells(start_row=1,end_row=1,start_column=1,end_column=len(columns))
    s.append([columns[0],'项目明细']);s.merge_cells(start_row=2,end_row=2,start_column=2,end_column=len(columns))
    s.merge_cells('A2:A3');s.append([None]+columns[1:])
    for row in rows:s.append(row)
    for col in 'ABCDEFG':s.column_dimensions[col].width=25
    s.freeze_panes='B4'
    path=D/(name+'.xlsx');w.save(path)
    return spreadsheet(path)
snap=ROOT/'.scratch/formal_snapshot'
if not snap.exists():
    shutil.copytree(RAW,snap/'raw')
    for path in (STORE/'meta.json',STORE/'embeddings.npy',CORPUS/'chunks.jsonl'):
        shutil.copy2(path,snap/path.name)
src=snap/'raw'
info=[]
for f in sorted(src.glob('*/*.txt')):
    info.append([f.parent.name+'/'+f.name,hashlib.sha256(f.read_bytes()).hexdigest()])
(D/'原语料摘要.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),'utf8')
book=next(src.glob('tushuguan/图书借阅规则.txt'))
items=[s.strip() for s in book.read_text('utf8').splitlines() if s.strip()]
start=items.index('教职工')
library=sheet('图书借阅权限节选',['读者类型','借书量（册）','借期','允许续借次数','预约量（册）','委托量（册）','欠款停借限制（元）'],[items[i:i+7] for i in range(start,start+42,7)])
assert '本科生' in library and '借期=30天' in library
course=sheet('2026至2027学年第二学期本科选课安排',['轮次','选课方式','开放查询','开始时间','截止时间'],[['初选','意愿值','2026年12月10日10时','12月10日16时','12月14日16时'],['复选','即选即中','2026年12月22日10时','12月22日13时','12月23日13时']])
assert '截止时间=12月23日13时' in course
course+='\n该轮选课面向在校本科生，第二学士学位学生也可参加，微专业不在此次范围内。校级通识核心课与通识拓展课另行安排。开课后，每学期退课上限为两门。'
english='2026至2027学年第二学期英语选课要求。2025级学生和2026级四级起点学生应选择一门2学分课程。2026级三级起点学生应选大学英语IV，教学班代码为26j3q4j。'
for i in [1,2,3]:
    shutil.copyfile(ROOT/f'.scratch/scan{i}.txt',D/f'扫描件{i}未校对OCR.txt')
(D/'来源说明.md').write_text(f'''# 校园补充语料

两份合并表头工作簿均按真实资料重排，表头样式为测试设计，并非学校发布的 Excel 原件。

- [教务处选课通知]({url})，2026年12月9日。按第三、四节整理轮次表，第五节整理英语分支条件。仅适用于该学期。
- 图书借阅权限节选来自 data/raw_documents/tushuguan/图书借阅规则.txt 第五条的前六类读者，对照 data/1.pdf。临时借阅和通用证存在空列，未推断。
- data/1.pdf、2.pdf、3.pdf 为图书借阅、违章、公共空间三份网页扫描原件。用本地 OCR 处理 7 页。扫描表中出现“本科牛”“30人”等误识别，原件已有同源文本，故识别稿仅供诊断，不进入问答。
- 正式实验使用扩库前快照 .scratch/formal_snapshot 和 .scratch/ablation。新增两个教务条目及一个借阅表节选不计入原实验。
''','utf8')
kb=KBManager()
for domain,title,text,source in [('jiaowu','2026至2027学年第二学期本科选课安排（整理）',course,url),('jiaowu','2026至2027学年第二学期英语选课要求（节选）',english,url),('tushuguan','图书借阅权限表（六类读者节选）',library,'图书借阅规则第五条（校图书馆）')]:
    path=D/(title+'.txt')
    path.write_text(text,'utf8')
    dest=RAW/domain/(title+'.txt')
    if dest.exists() and text not in dest.read_text('utf8'):raise ValueError(dest)
    kb.add_file_no_index(path,domain,title,source)
print(kb.rebuild_index(),flush=True)
rag=RAGPipeline()
checks=[]
for q,gold in [('2026至2027学年第二学期复选截止时间','12月23日13时'),('2026级三级起点学生选哪门英语课','26j3q4j'),('图书借阅权限表本科生能借多久','借期=30天')]:
    docs=rag.retrieve(q,5)
    checks.append(dict(question=q,evidence=gold,rank=next((i for i,c in enumerate(docs,1) if gold in c.text),0)))
print(checks)
(D/'补充检索验收.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),'utf8')
