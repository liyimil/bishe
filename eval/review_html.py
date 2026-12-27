from pathlib import Path
import markdown,html,csv
d=Path(__file__).resolve().parent/'results/formal61/独立复评'
src=d/'跨模型评价实验报告.md'
rows=list(csv.DictReader((d/'逐答评分对照.csv').open(encoding='utf-8-sig')))
out=['''<!doctype html><html lang="zh"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>校园问答 · 跨模型评价</title>
<style>
body{margin:auto;max-width:1000px;padding:4vw;color:#20374b;font:16px/1.8 "Microsoft YaHei",sans-serif}h1{font-size:clamp(26px,4vw,38px);line-height:1.35}h2{margin-top:2em;border-top:1px solid #cad7e4;padding-top:1em;font-size:22px;color:#16558c}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:9px 12px;text-align:left;border-bottom:1px solid #cddce4}th{background:#17436b;color:white}tr:nth-child(even){background:#f1f6fa}a,summary{color:#006659}a{font-weight:bold}section{overflow:auto}nav{background:#edf6f5;padding:12px;position:sticky;top:0}select,input{padding:7px;max-width:90%;border:1px solid #94b7b7;border-radius:4px;margin:3px}details{padding:14px 0;border-bottom:1px solid #d6e6e6}summary{cursor:pointer}b{color:#a34416}small{letter-spacing:2px;color:#557384}@media print{nav,details,#listTitle{display:none}tr,h2{break-inside:avoid}h2{break-after:avoid}body{font-size:11pt;padding:0}}</style><small>NUAA　 /　 CAMPUS QA　　 61 题　·　183 条回答</small>　　 <a href="#listTitle">查看分歧 ↓</a>''']
out.append(markdown.markdown(src.read_text('utf-8-sig'),extensions=['tables']).replace('<table>','<section><table>').replace('</table>','</table></section>'))
out.append('''<h2 id=listTitle>逐答核查</h2><nav><input id=q placeholder="题号、问题或答案"><select id=arm><option value="">全部方案</option><option>纯模型</option><option>普通 RAG</option><option>增强 RAG</option></select><select id=filter><option value="diff">所有分歧</option><option>幻觉</option><option>相关性</option><option>拒答</option><option value="">全部回答</option></select> <span id=count></span></nav>''')
for r in rows:
 x={k:html.escape(v) for k,v in r.items()}
 out.append(f"""<details data-arm="{x['方案']}" data-kind="{x['分歧']}"><summary>{x['题号']}　{x['方案']}　{x['问题']}　<b>{x['分歧']}</b></summary><p>原回答　{x['回答']}</p><p>参考答案　{x['标准答案']}</p><p>依据　{x['标准文档'] or '库外'}　{x['标准证据']}</p><table><tr><th>维度</th><th>本轮</th><th>DeepSeek</th></tr>""")
 for k in ['幻觉','相关性','拒答']:out.append(f'<tr><td>{k}</td><td>{x[k]}</td><td>{x["DS"+k]}</td></tr>')
 out.append(f"""</table><p>匿名位 {x['匿名位']}　·　{x['引文检查']}</p>同题判据　{x['同题判据']}</details>""")
out.append('''<script>const get=id=>document.getElementById(id);function apply(){let n=0;for(const e of document.querySelectorAll("details")){const f=get("filter").value;e.hidden=!(e.dataset.arm.includes(get("arm").value)&&(f==="diff"?e.dataset.kind:e.dataset.kind.includes(f))&&e.textContent.toLowerCase().includes(get("q").value.trim().toLowerCase()));if(!e.hidden)n++}get("count").textContent=n+" 条"}document.oninput=apply;apply()</script></html>''')
src.with_suffix('.html').write_text(''.join(out),'utf8')

