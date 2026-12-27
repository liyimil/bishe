const $ = id => document.getElementById(id);
const paths = {
 plus:'M12 5v14M5 12h14', close:'M6 6l12 12M18 6L6 18',
 chat:'M5 4h14a3 3 0 0 1 3 3v9a3 3 0 0 1-3 3H9l-6 3V7a3 3 0 0 1 2-3ZM8 10h9M8 14h5',
 book:'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14',
 logs:'M5 3h11l4 4v14H5ZM9 9h4m-4 4h7m-7 4h7',search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6',
 cap:'M1 9l11-5 11 5-11 5zM5 11v6q7 5 14 0v-6m3-1v6',
 panel:'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2ZM9 4v16',
 sliders:'M3 7h3m5 0h10M3 17h10m5 0h3M11 7a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0ZM18 17a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0Z',
 up:'M12 20V4m-7 7 7-7 7 7',arrow:'M6 18 18 6M7 6h11v11',
 refresh:'M21 10a9 9 0 0 0-15-5L3 8m0-5v5h5M3 14a9 9 0 0 0 15 5l3-3m0 5v-5h-5',
 home:'M3 10l9-7 9 7v11h-6v-7H9v7H3z',
 award:'M19 9A7 7 0 1 1 5 9a7 7 0 1 1 14 0ZM8 15l-1 7 5-3 5 3-1-7',
 copy:'M9 9h12v12H9zM15 6V3H3v12h3',trash:'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7'
};
const icon = name => '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="'+paths[name]+'"/></svg>';
document.querySelectorAll('[data-i]').forEach(e=>e.innerHTML=icon(e.dataset.i));
function esc(v){const s=document.createElement('span');s.textContent=String(v??'');return s.innerHTML.replaceAll('"','&quot;')}
const storage='nuaa-conversations-v1', input=$('question'), dialog=document.querySelector('dialog');
let info, recent=[], active=null, busy=false, page='home', batch=0, records, timer;
try { recent=JSON.parse(localStorage.getItem(storage)||'[]') } catch {}
function useRank(){return localStorage.getItem('nuaa-rank')===null?['full','rerank'].includes(info?.mode):localStorage.getItem('nuaa-rank')==='1'}
let topK=Number(localStorage.getItem('nuaa-k'))||5;
function toast(msg){$('toast').textContent=msg;$('toast').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('toast').hidden=true,3200)}
async function api(endpoint, data, signal){
 const form=data instanceof FormData;
 const res=await fetch('/api/'+endpoint,data?{signal,method:'POST',headers:{'X-NUAA':'web',...(form?{}:{'Content-Type':'application/json'})},body:form?data:JSON.stringify(data)}:{});
 if(!res.ok){const err=await res.json().catch(()=>({}));throw Error(typeof err.detail==='string'?err.detail:'操作失败，请检查输入或服务状态')}
 return endpoint==='ask'?res:res.json()
}
async function sync(){
 info=await api('info');
 $('count').textContent=info.n_docs+' 篇文档';
 $('online').textContent=info.synced?'知识库在线':'待同步';
 $('online').classList.toggle('on',info.synced);
 document.querySelectorAll('nav [hidden]').forEach(el=>el.hidden=!info.admin)
}
const prompts=[
 ['cap','补考没过还能重修吗？'],['book','图书馆借书可以续借几次？'],['award','临时困难补助怎么申请？'],['home','宿舍里可以使用电煮锅吗？'],
 ['cap','本科生转专业有什么条件？'],['book','借的书逾期了怎么处理？'],['award','校内勤工助学怎么申请？'],['logs','学生户口必须迁到学校吗？'],
 ['cap','平均学分绩点怎么算？'],['book','意愿值选课是什么意思？'],['award','家庭经济困难学生如何认定？'],['home','入住学生宿舍有哪些注意事项？']
];
function cards(){
 $('cards').innerHTML=prompts.slice(batch,batch+4).map(([i,q])=>'<button><span class="badge">'+icon(i)+'</span>'+q+icon('arrow')+'</button>').join('');
 for (const el of $('cards').children)el.onclick=()=>{input.value=el.textContent;input.focus()}
}
$('refresh').onclick=()=>{batch=(batch+4)%prompts.length;cards()};
$('toggle').onclick=()=>document.body.classList.toggle(matchMedia('(max-width:820px)').matches?'open':'fold');
$('veil').onclick=()=>document.body.classList.remove('open');
function save(){
 recent=recent.slice(0,30);
 try{localStorage.setItem(storage,JSON.stringify(recent))}catch{toast('浏览器空间不足，本次对话未保存')}
 histories()
}
function histories(){
 const list=$('history');list.replaceChildren();
 for(const item of recent.filter(t=>t.turns.some(e=>e.q.includes($('search').value.trim())))){
  const row=document.createElement('div');
  row.className='row'+(active===item&&page==='home'?' selected':'');
  row.innerHTML='<button>'+esc(item.turns[0].q)+'</button><button title="删除本地对话">'+icon('trash')+'</button>';
  row.firstChild.onclick=()=>switchPage('home',item);
  row.lastChild.onclick=()=>{if(!busy&&confirm('删除这条浏览器历史？后台访问日志将保留。')){recent=recent.filter(t=>t!==item);if(active===item)switchPage('home');save()}};
  list.append(row)
 }
 if(!list.childElementCount)list.innerHTML='<p>'+(recent.length?'没有匹配的对话':'暂无历史对话')+'</p>'
}
$('searchBtn').onclick=()=>{const s=$('search');s.hidden=!s.hidden;s.value='';histories();if(!s.hidden)s.focus()};
$('search').oninput=histories;
async function switchPage(target,item=null){
 if(busy)return toast('请等待当前回答完成');
 page=target;if(target==='home')active=item;document.body.classList.remove('open');
 $('home').hidden=target!=='home';$('manage').hidden=target==='home';
 document.querySelectorAll('[data-page]').forEach(b=>{const on=b.dataset.page===page;b.classList.toggle('active',on);if(on)$('pageName').textContent=$('heading').textContent=b.textContent});
 histories();document.querySelector('main').scrollTop=0;
 if(page==='home'){input.value='';input.style.height='';render();return}
 records=null;$('filter').value='';$('table').replaceChildren();$('stats').replaceChildren();$('dashboard').replaceChildren();
 const docs=page==='docs';
 $('filter').placeholder=docs?'搜索文档名称':'搜索日志内容';
 $('upload').hidden=$('rebuild').hidden=!docs;$('limit').hidden=docs;
 $('category').innerHTML=docs?'<option value="">全部分类</option>'+options():'<option value="qa">问答记录</option><option value="ops">知识库操作</option>';
 await reload()
}
document.querySelectorAll('[data-page]').forEach(b=>b.onclick=()=>switchPage(b.dataset.page,active));
$('new').onclick=()=>{switchPage('home');input.focus()};
document.onkeydown=e=>{if(dialog.open)return;if(e.key==='Escape')$('veil').click();if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){e.preventDefault();$('new').click()}};
function source(c){
 const link=/^https?:\/\//i.test(c.source_url)?'<a target="_blank" rel="noopener noreferrer" href="'+esc(c.source_url)+'">查看原文 ↗</a>':'本地文档';
 return '<details><summary>['+c.index+'] '+esc(c.doc)+' · 第 '+(c.chunk_index+1)+' 片</summary><div class="source">'+esc(c.text)+'</div><div class="meta">'+[c.section,c.status,c.doc_no,c.parent_id?'已展开父段':'','综合得分 '].filter(Boolean).map(esc).join(' · ')+c.score.toFixed(3)+' '+link+'</div></details>'
}
function render(){
 const m=$('messages');m.hidden=!active;$('home').classList.toggle('talking',!!active);if(!active)return;
 m.innerHTML='<div class="transcript">'+active.turns.map((t,i)=>{
  const refs=t.refs?.length?'<small>'+(t.cited?'引用来源':'相关资料')+'</small>'+t.refs.map(source).join(''):'';
  const meta=t.timing?'<div class="meta">检索 '+Math.round(t.timing.retrieve)+' ms · 总耗时 '+(t.timing.total/1000).toFixed(2)+' s'+(t.fallback?' · 已回退至原排序':'')+'<button title="复制回答">'+icon('copy')+'复制</button></div>':'';
  return '<div class="mine">'+esc(t.q)+'</div><div class="reply"><img src="/static/mark.svg" alt="智问"><div><p>'+esc(t.answer||'正在查找校园资料…').replace(/\[(\d+)\]/g,(raw,n)=>t.cited&&t.refs?.some(c=>c.index===Number(n))?'<button class="cite" data-ref="'+n+'" aria-label="展开出处 '+n+'">'+raw+'</button>':raw)+'</p>'+(t.failed?'<button class="retry" data-turn="'+i+'">重新提问</button>':'')+refs+meta+'</div></div>'
 }).join('')+'</div>';
 m.querySelectorAll('.cite').forEach(btn=>btn.onclick=()=>{
  const ref=Array.from(btn.closest('.reply').querySelectorAll('details')).find(el=>el.querySelector('summary').textContent.startsWith('['+btn.dataset.ref+']'));
  if(ref){ref.open=true;ref.querySelector('summary').focus({preventScroll:true});ref.scrollIntoView({block:'nearest'})}
 });
 m.querySelectorAll('.retry').forEach(btn=>btn.onclick=()=>{
  if(busy)return;
  input.value=active.turns[Number(btn.dataset.turn)].q;input.oninput();input.focus()
 });
 m.querySelectorAll('.meta button').forEach(b=>b.onclick=async()=>{try{await navigator.clipboard.writeText(b.closest('.reply').querySelector('p').textContent);toast('回答已复制')}catch{toast('请选中文字复制')}});
 m.scrollTop=m.scrollHeight
}
let pending;
const sendButton=$('send'), arrowMarkup=sendButton.innerHTML;
function sendState(waiting){
 busy=waiting;
 sendButton.innerHTML=waiting?'<span aria-hidden="true">■</span>':arrowMarkup;
 sendButton.title=waiting?'停止接收回答':'发送';
 sendButton.setAttribute('aria-label',sendButton.title)
}
async function send(){
 const q=input.value.trim();if(!q||busy)return input.focus();
 const history=(active?.turns||[]).filter(t=>t.timing).slice(-3).flatMap(t=>[{role:'user',content:t.q},{role:'assistant',content:t.answer}]);
 active??={turns:[]};const turn={q};active.turns.push(turn);
 pending=new AbortController();sendState(true);input.value='';input.style.height='';render();
 try{
  const res=await api('ask',{question:q,history,top_k:topK,rerank:useRank()},pending.signal);
  const reader=res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf='';
  while(true){
   const {value,done}=await reader.read();if(done)break;
   const lines=(buf+value).split('\n');buf=lines.pop();
   for(const l of lines.filter(Boolean)){
    const ev=JSON.parse(l);if(ev.error)throw Error(ev.error);
    Object.assign(turn,ev)
   }
   const m=$('messages'),last=m.querySelector('.reply:last-child p');if(turn.answer)last.textContent=turn.answer;m.scrollTop=m.scrollHeight
  }
  if(!turn.done)throw Error('回答中断，请稍后重试');
  recent=[active,...recent.filter(t=>t!==active)];save()
  }catch(err){
  turn.answer=err.name==='AbortError'?'已停止接收回答，可编辑问题后重新发送。':err.message;
  turn.failed=true;
  if(!input.value)input.value=q
 }
 finally{pending=null;sendState(false);render()}
}
$('send').onclick=()=>busy?pending?.abort():send();
input.onkeydown=e=>{if(e.key==='Escape'&&busy)pending?.abort();if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send()}};
input.oninput=()=>{input.style.height='auto';input.style.height=Math.min(input.scrollHeight,145)+'px'};
function modal(title,fields,label,action){
 $('dialogTitle').textContent=title;$('error').textContent='';$('fields').innerHTML=fields;$('confirm').textContent=label;
 $('form').onsubmit=async e=>{
  e.preventDefault();$('confirm').disabled=true;$('confirm').textContent='处理中…';
  try{await action(new FormData($('form')));dialog.close()}catch(err){$('error').textContent=err.message}
  finally{$('confirm').disabled=false;$('confirm').textContent=label}
 };dialog.showModal()
}
$('close').onclick=()=>dialog.close();
$('settings').onclick=$('kb').onclick=()=>{
 if(!info)return;
 modal('问答设置','校园知识库 · '+info.n_docs+' 篇文档 / '+info.n_chunks+' 个片段<br>流程编排 · LangChain<br>检索模型 · '+esc(info.embed_model)+'<br>生成模型 · '+esc(info.model)+'<label>每次检索的片段数（1–10）<input type="number" name="k" min="1" max="10" required value="'+topK+'"></label><label>本地 BGE 重排<select name="rank"><option value="0">关闭 · 快速检索</option><option value="1" '+(useRank()?'selected':'')+'>开启 · 实验模式</option></select></label><small>按 Enter 发送，Shift + Enter 换行。最近 30 条对话保存在本机浏览器中。</small>','保存设置',f=>{localStorage.setItem('nuaa-rank',f.get('rank'));topK=Number(f.get('k'));localStorage.setItem('nuaa-k',topK);toast('设置已保存')})
};
const options=()=>Object.entries(info.domains).map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v)+'</option>').join('');
async function reload(){
 const target=page;
 try{
  await sync();
  const result=await api(target==='docs'?'docs':'logs?limit='+$('limit').value);
  if(page!==target)return;
  records=result;const s=result.stats;
  const stats=target==='docs'?[['文档总数',info.n_docs],['知识片段',info.n_chunks],['向量数量',info.n_vectors]]:[['累计提问',s.total],['拒答次数',s.refused||0],['平均耗时',s.total?(s.total_ms_mean/1000).toFixed(2)+' s':'—']];
  $('stats').innerHTML=stats.map(([a,b])=>'<div>'+a+'<b>'+b+'</b></div>').join('');
  dashboard();table()
 }catch(e){toast(e.message)}
}
function table(){
 if(!records)return;
 const category=$('category').value,word=$('filter').value.trim().toLowerCase();
 let heads,rows;
 if(page==='docs'){
  heads=['文档名称','分类','片段','大小','采集日期','操作'];
  rows=records.flatMap((d,i)=>category&&category!==d.domain?[]:[[d.title,info.domains[d.domain],d.n_chunks,(d.chars/1024).toFixed(1)+' KB',d.collect_date,i]])
 }else if(category==='qa'){
  heads=['问题','意图','状态','时间','总耗时','追踪'];
  rows=records.qa.map((d,i)=>[d.question,intentName(d.trace),outcome(d),d.ts,(d.latency_ms?.total??'—')+' ms',i])
 }else{
  heads=['时间','操作','详情'];
  rows=records.ops.map(({ts,op,...d})=>[ts,({upload:'上传',delete:'删除',reindex:'重建'})[op]||op,JSON.stringify(d)])
 }
 rows=rows.filter(r=>(r.join(' ')+(page==='logs'&&category==='qa'?' '+records.qa[r[5]].answer:'')).toLowerCase().includes(word));
 $('table').innerHTML='<table><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((x,i)=>'<td>'+(page==='logs'&&category==='qa'&&i===5?'<button class="inspect" data-trace="'+x+'">详情</button>':page==='docs'&&i===5?'<button aria-label="删除文档" data-remove="'+x+'">'+icon('trash')+'</button>':esc(x))+'</td>').join('')+'</tr>').join('')+'</tbody></table>'+(rows.length?'':'<p style="padding:32px;text-align:center">暂无记录</p>');
 document.querySelectorAll('[data-trace]').forEach(b=>b.onclick=()=>showTrace(records.qa[+b.dataset.trace]));
 document.querySelectorAll('[data-remove]').forEach(b=>b.onclick=()=>{
  const {domain,title}=records[Number(b.dataset.remove)];
  modal('删除文档','确定删除《'+esc(title)+'》及关联文件？删除后会自动更新索引。','确认删除',async()=>{await api('delete',{domain,title});await reload();toast('文档已删除')})
 })
}
$('reload').onclick=$('limit').onchange=reload;
$('filter').oninput=$('category').onchange=table;
$('upload').onclick=()=>modal('上传文档','<label>选择文件（可多选）<input type="file" name="files" multiple required accept=".pdf,.docx,.xls,.xlsx,.txt,.md"></label><label>分类<select name="domain">'+options()+'</select></label><label>标题（单文件可选）<input name="title" placeholder="默认使用文件名"></label><small>同分类同名文件将被更新，请确认后上传。</small>','上传并更新索引',async f=>{
 const r=await api('upload',f);await reload();toast('已上传 '+r.count+' 篇'+(r.failed.length?'，解析失败：'+r.failed.join('、'):''))
});
$('rebuild').onclick=()=>modal('重建索引','<label>检索模式<select name="profile">'+Object.entries({flat:'固定切片',parent:'父子分块',context:'标题与章节增强',both:'父子分块＋标题与章节增强'}).map(([v,t])=>'<option value="'+v+'" '+(v===info.profile?'selected':'')+'>'+t+'</option>').join('')+'</select></label><label>切片长度（128–510）<input required type="number" min="128" max="510" name="size" value="'+info.params[0]+'"></label><label>重叠长度（0–200）<input required type="number" min="0" max="200" name="overlap" value="'+info.params[1]+'"></label><small>向量化在本机完成。更改切片参数会影响评测集的片段编号。</small>','确认重建',async f=>{
 const r=await api('reindex',Object.fromEntries(f));await reload();toast('已重建 '+r.n_chunks+' 个片段，复用 '+r.n_cached+' 个向量')
});
cards();histories();sync().catch(()=>{$('online').textContent='连接失败';toast('无法连接知识库，请刷新')});
