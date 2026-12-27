// 管理页沿用本地日志，历史记录不补造缺失的阶段数据。
const modeNames={lexical:'词项',dense:'向量',fusion:'双路融合',hybrid:'原混合',route:'混合 + 路由',rerank:'混合 + 重排',full:'路由 + 重排'};
const stageNames={route:'意图与改写',recall:'混合召回',rerank:'本地重排',generate:'模型生成'};
const intents={general:'全库',greeting:'问候',outside:'非校园'};
function intentName(t){return info.domains[t?.intent]||intents[t?.intent]||'未记录'}
function outcome(d){return d.trace?.outcome==='error'?'失败':d.refused?'拒答':'已答'}
function bars(values,unit){
 const max=Math.max(1,...values.map(x=>x[1]));
 return values.map(([label,num])=>'<div class="meter"><span>'+esc(label)+'</span><i><b style="width:'+100*num/max+'%"></b></i><span>'+esc(num)+unit+'</span></div>').join('')||'<small>暂无可用记录</small>'
}
function dashboard(){
 const el=$('dashboard');
 el.replaceChildren();
 if(page!=='logs')return;
 const data=records.qa.filter(x=>x.trace?.id), totals=new Map(),stages=[];
 for(const d of data){
  const name=intentName(d.trace);
  totals.set(name,(totals.get(name)||0)+1)
 }
 for(const [key,label] of Object.entries(stageNames)){
  const values=data.map(x=>x.trace.stages?.[key]).filter(Number.isFinite);
  if(values.length)stages.push([label,+(values.reduce((a,b)=>a+b,0)/values.length).toFixed(1)])
 }
 el.innerHTML='<div class="charts"><article><h3>咨询分布 <small>最近 '+records.qa.length+' 条中有 '+data.length+' 条追踪</small></h3>'+bars([...totals].sort((a,b)=>b[1]-a[1]),' 次')+'</article><article><h3>阶段平均耗时 <small>仅统计有记录的阶段</small></h3>'+bars(stages,' ms')+'</article></div>';
 const sets=Object.entries(records.reports||{});
 if(!sets.length)return;
 const exp=document.createElement('details');
 exp.className='experiments';
 exp.innerHTML='<summary>离线检索实验 · 查看方案对比</summary>'+sets.map(([split,r])=>'<h3>'+(split==='test'?'测试集':'开发集')+' · '+r.n+' 题 <small>'+esc(r.created.slice(0,10))+'</small></h3><div class="gridscroll"><table><thead><tr><th>方案</th><th>Recall@3</th><th>MRR@5</th><th>证据覆盖@3</th><th>P95</th></tr></thead><tbody>'+Object.entries(r.metrics).map(([k,m])=>'<tr><td>'+esc(modeNames[k])+'</td><td><b>'+(m.r3*100).toFixed(2)+'%</b></td><td>'+m.mrr5.toFixed(3)+'</td><td>'+(m.ev3*100).toFixed(2)+'%</td><td>'+Math.round(m.p95)+' ms</td></tr>').join('')+'</tbody></table></div>').join('');
 el.append(exp)
}
function showTrace(d){
 const t=d.trace||{}, hits=d.retrieved||[];
 const stages=Object.entries(t.stages||{}).map(([k,v])=>[stageNames[k]||k,v]);
 const candidates=(t.candidates||[]).map((c,i)=>{
  const pos=t.selected?.indexOf(c.id)??-1;
  return '<li><b>'+(i+1)+' → '+(pos<0?'未入选':pos+1)+'</b> '+esc(c.id)+'<small> 召回 '+esc(c.score)+(c.ce==null?'':' · 重排 '+esc(c.ce))+'</small></li>'
 }).join('');
 const title=esc(outcome(d))+' · '+esc(intentName(t))+' · '+esc(d.model);
 const refs=hits.map((h,i)=>'<details><summary>['+(i+1)+'] '+esc(h.doc)+(t.cited?.includes(i+1)?' · 已引用':'')+'</summary>'+esc(h.preview)+'</details>').join('');
 modal('问答追踪','<div class="trace"><small>'+esc(d.ts)+' · '+esc(t.id||'历史记录')+'</small><h3>'+esc(d.question)+'</h3>'+title+
  (t.error?'<p>失败阶段 '+esc(stageNames[t.stage]||t.stage)+' · '+esc(t.error)+'</p>':'')+
  (t.fallback?'<p>重排不可用，已回退至原排序 · '+esc(t.fallback)+'</p>':'')+
  (t.id?'<p>流程编排　'+esc(t.engine||'原流程')+'<br>检索方案　'+esc(modeNames[t.mode])+'<br>问题改写　'+esc(t.resolved)+'<br>词项扩展　'+esc(t.lexical)+'</p>':'')+
  bars(stages,' ms')+'<p>首字 '+esc(d.latency_ms?.ttft??'—')+' ms · 总计 '+esc(d.latency_ms?.total??'—')+' ms</p>'+
  (candidates?'<details><summary>候选排序变化</summary><ul>'+candidates+'</ul></details>':'')+
  '<h3>回答与依据</h3><p>'+esc(d.answer||'未生成回答')+'</p>'+
  (t.invalid?.length?'无效引用 '+esc(t.invalid.join(', ')):'')+refs+'</div>','关闭',()=>{})
}

