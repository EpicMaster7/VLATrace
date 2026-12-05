(() => {
'use strict';
let summaries=[], episode=null, reference=null, comparison=null, frameIndex=0, playing=false, timer=null;
const $=id=>document.getElementById(id);
const fmt=(v,n=3)=>Number(v).toFixed(n);
const safe=t=>String(t??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let toastTimer;
function toast(message){const t=$('toast');t.textContent=message;t.classList.add('visible');clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.classList.remove('visible'),2800)}
async function api(path,options){const r=await fetch(path,options);if(!r.ok){let err;try{err=(await r.json()).detail}catch{};throw new Error(err||`${r.status} ${r.statusText}`)}return r.json()}
function setText(id,v){$(id).textContent=v}
async function init(){
 try{
   summaries=await api('/api/episodes');
   if(!summaries.length)throw new Error('No episodes found');
   setText('runCount',String(summaries.length).padStart(2,'0'));
   $('referenceSelect').innerHTML=summaries.filter(s=>s.outcome==='success').map(s=>`<option value="${safe(s.id)}">${safe(s.title)}</option>`).join('');
   $('referenceSelect').value='clean';
   renderEpisodeList();
   await selectEpisode(summaries.some(s=>s.id==='vla_red_green_stale_camera_0')?'vla_red_green_stale_camera_0':summaries[0].id);
 }catch(e){toast('Could not load episodes: '+e.message);console.error(e)}
}
function renderEpisodeList(){
 $('episodeList').innerHTML=summaries.map(s=>`<button class="run ${episode?.id===s.id?'active':''}" data-id="${safe(s.id)}"><span class="run-icon ${s.outcome==='success'?'ok':'fail'}">${s.outcome==='success'?'●':'◆'}</span><div><strong>${safe(s.title)}</strong><small>${safe(s.summary.steps)} steps · ${s.outcome.toUpperCase()}${s.synthetic===false?' · imported':''}</small></div></button>`).join('');
 $('episodeList').querySelectorAll('.run').forEach(b=>b.addEventListener('click',()=>selectEpisode(b.dataset.id)));
}
async function selectEpisode(eid){
 stop();episode=await api('/api/episodes/'+encodeURIComponent(eid));frameIndex=0;
 const learned=!!episode.model_trained;
 let refs=summaries.filter(s=>s.outcome==='success' && (learned ? s.id.startsWith('vla_') && s.task===episode.task : !s.id.startsWith('vla_')));
 if(!refs.length)refs=summaries.filter(s=>s.outcome==='success');
 $('referenceSelect').innerHTML=refs.map(s=>`<option value="${safe(s.id)}">${safe(s.title)}</option>`).join('');
 const defaultRef=refs.find(s=>s.id.includes('_nominal_'))||refs.find(s=>s.id==='clean')||refs[0];
 $('referenceSelect').value=defaultRef.id;
 reference=await api('/api/episodes/'+encodeURIComponent(defaultRef.id));
 comparison=await api('/api/compare/'+encodeURIComponent(reference.id)+'/'+encodeURIComponent(episode.id));
 renderEpisodeList();renderEpisodeMeta();renderFrame();
}
async function changeReference(){try{reference=await api('/api/episodes/'+encodeURIComponent($('referenceSelect').value));comparison=await api('/api/compare/'+reference.id+'/'+episode.id);renderEpisodeMeta();renderFrame()}catch(e){toast(e.message)}}
function renderEpisodeMeta(){
 setText('crumbTitle',episode.title);
 setText('statFrames',episode.summary.steps);
 setText('statChunks',episode.summary.chunks);
 setText('statGap',fmt(episode.summary.mean_action_gap,4));
 setText('statAligned',fmt(comparison.mean_aligned_distance,3));
 $('outcomeBadge').className='bigStatus '+(episode.outcome==='success'?'ok':'fail');
 setText('outcomeBadge',episode.outcome==='success'?'● COMPLETED':'● FAILED EPISODE');
 setText('queryStatus',episode.outcome.toUpperCase());$('queryStatus').className=episode.outcome==='success'?'okay':'bad';
 setText('referenceStatus',reference.outcome.toUpperCase());
 setText('divergenceStep',comparison.first_sustained_divergence_step===null?'NOT FLAGGED':`t = ${comparison.first_sustained_divergence_step}`);
 setText('faultTag',episode.injected_fault==='none'?'NO INJECTED FAULT':episode.injected_fault.replaceAll('_',' ').toUpperCase());
 setText('languageInstruction',`“${episode.task}”`);
 $('vlaResults').style.display=episode.model_trained?'block':'none';
 $('cameraWindow').style.display=episode.model_trained?'block':'none';
 if(episode.model_trained){
   document.querySelector('.sceneTag').textContent='SIMULATED WORLD STATE · POLICY GROUNDING';
   document.querySelector('.scopeBox p').textContent='Learned-policy episodes use rendered 40×40 RGB + tokenized instructions to select waypoints. Robot actuation/grasp remains scripted.';
 }else{
   document.querySelector('.sceneTag').textContent='SIMULATED WORKSPACE · SCRIPTED CONTROLLER';
 }

 const d=$('diagnostics');
 d.innerHTML=episode.diagnostics.map(x=>`<div class="finding ${x.kind==='success'?'success':''}" data-step="${x.first_step}" role="button" tabindex="0"><span class="findingIcon">${x.kind==='success'?'✓':'!'}</span><div><b>${safe(x.title)}</b><p>${safe(x.detail)}</p><small>JUMP TO STEP ${x.first_step} →</small></div></div>`).join('');
 d.querySelectorAll('.finding').forEach(card=>{card.onclick=()=>seek(+card.dataset.step);card.onkeydown=e=>{if(e.key==='Enter')seek(+card.dataset.step)}});
 $('scrubber').max=episode.frames.length-1;
 setText('rulerMid',(episode.frames.length/episode.fps/2).toFixed(1)+'s');
 setText('rulerEnd',(episode.frames.length/episode.fps).toFixed(1)+'s');
 renderSignalChart();renderCompareChart();
}
function seek(i){if(!episode)return;frameIndex=Math.max(0,Math.min(episode.frames.length-1,Math.round(i)));renderFrame()}
function renderFrame(){if(!episode)return;let f=episode.frames[frameIndex];
 $('scrubber').value=frameIndex;
 setText('stepLabel',`STEP ${frameIndex} / ${episode.frames.length-1}`);
 setText('phaseBadge',f.action.mode.toUpperCase());
 setText('playerTime',`${fmt(f.timestamp,2)} / ${fmt(episode.summary.duration_sec,2)}s`);
 setText('timeInfo',`t = ${fmt(f.timestamp,2)}s`);
 setText('cmdXY',f.action.predicted.map(v=>fmt(v)).join(', '));
 setText('execXY',f.action.executed.map(v=>fmt(v)).join(', '));
 setText('planHolding',f.action.predicted_holding?'Yes':'No');
 setText('actualHolding',f.state.holding?'Yes':'No');
 setText('chunkName',`CHUNK #${String(f.action.chunk_id).padStart(2,'0')}`);
 const chunk=episode.chunks[f.action.chunk_id];
 if(f.observation.camera_png){$('cameraFrame').src=f.observation.camera_png;}
 const telem=$('vlaTelemetry');
 telem.style.display=episode.model_trained?'block':'none';
 if(episode.model_trained){
   const xy=chunk.predicted_waypoint||f.observation.policy_waypoint;
   telem.innerHTML=`<div><small>LEARNED VISUAL WAYPOINT</small><strong>${fmt(xy[0])}, ${fmt(xy[1])}</strong></div><div><small>GROUNDING ERROR vs SIM TRUTH</small><strong>${fmt(f.signals.waypoint_grounding_error||0,3)}</strong></div>`;
 }
 $('actionRows').innerHTML=chunk.predictions.map((p,j)=>`<tr class="${j===f.action.chunk_offset?'focus':''}"><td>${String(chunk.start_step+j).padStart(2,'0')} ${j===f.action.chunk_offset?'◀':''}</td><td>${p.command[0]>=0?'+':''}${fmt(p.command[0])}</td><td>${p.command[1]>=0?'+':''}${fmt(p.command[1])}</td><td>${safe(p.mode)}</td></tr>`).join('');
 drawScene(f,chunk);highlightSignals();
}
function stop(){playing=false;clearInterval(timer);setText('playButton','▶')}
function play(){if(!episode)return;if(playing){stop();return}if(frameIndex===episode.frames.length-1)seek(0);playing=true;setText('playButton','❚❚');timer=setInterval(()=>{if(frameIndex>=episode.frames.length-1){stop();return}seek(frameIndex+1)},1000/episode.fps)}
function drawScene(f,chunk){
 const cv=$('scene'),ctx=cv.getContext('2d'),W=cv.width,H=cv.height;
 const px=x=>55 + x*(W-110), py=y=>episode.model_trained ? 48+y*(H-96):H-48-y*(H-96);
 ctx.clearRect(0,0,W,H);ctx.fillStyle='#111d29';ctx.fillRect(0,0,W,H);
 const gradient=ctx.createRadialGradient(W*.42,H*.49,50,W*.5,H*.5,W*.9);
 gradient.addColorStop(0,'#1a2b36');gradient.addColorStop(1,'#101923');ctx.fillStyle=gradient;ctx.fillRect(0,0,W,H);
 ctx.strokeStyle='#34445055';ctx.lineWidth=1;
 for(let x=0;x<=1.001;x+=.1){ctx.beginPath();ctx.moveTo(px(x),35);ctx.lineTo(px(x),H-35);ctx.stroke()}
 for(let y=0;y<=1.001;y+=.1){ctx.beginPath();ctx.moveTo(35,py(y));ctx.lineTo(W-35,py(y));ctx.stroke()}
 ctx.strokeStyle='#465466';ctx.setLineDash([9,9]);ctx.strokeRect(36,34,W-72,H-68);ctx.setLineDash([]);
 const targ=f.world.target_xy;
 if(episode.model_trained && f.world.objects){
  for(const [nm,pos] of Object.entries(f.world.zones)){const [x,y]=pos;ctx.fillStyle=nm==='green'?'#3dba86': '#e8b44c';ctx.beginPath();ctx.arc(px(x),py(y),23,0,2*Math.PI);ctx.fill();ctx.fillStyle='#121d25';ctx.font='700 11px sans-serif';ctx.fillText(nm.toUpperCase(),px(x)-18,py(y)+4)}
  for(const [nm,pos] of Object.entries(f.world.objects)){const [x,y]=pos;ctx.fillStyle=nm==='red'?'#ec6a72':'#5893e1';ctx.fillRect(px(x)-14,py(y)-14,28,28)}
 }
 if(!episode.model_trained){
   ctx.fillStyle='#366c9350';ctx.strokeStyle='#59a9ceaa';ctx.lineWidth=3;
   roundRect(ctx,px(targ[0]) - 60,py(targ[1])-38,120,76,18,true,true);
   ctx.fillStyle='#97d5f6';ctx.font='700 13px sans-serif';ctx.textAlign='center';ctx.fillText('TARGET TRAY',px(targ[0]),py(targ[1])+61);
 }
 // reference whole path (ghost dotted)
 if(reference){ctx.save();ctx.beginPath();reference.frames.forEach((r,i)=>{const [x,y]=r.state.eef_xy;if(i===0)ctx.moveTo(px(x),py(y));else ctx.lineTo(px(x),py(y))});ctx.strokeStyle='#92abc088';ctx.lineWidth=2;ctx.setLineDash([5,7]);ctx.stroke();ctx.restore()}
 // actual history
 ctx.beginPath();episode.frames.slice(0,frameIndex+1).forEach((r,i)=>{const [x,y]=r.state.eef_xy;if(i===0)ctx.moveTo(px(x),py(y));else ctx.lineTo(px(x),py(y))});ctx.strokeStyle='#54daca';ctx.lineWidth=4;ctx.stroke();
 // chunk predicted future positions displayed starting at current position
 let preview=chunk.predictions.slice(f.action.chunk_offset);
 ctx.save();ctx.beginPath();ctx.moveTo(px(f.state.eef_xy[0]),py(f.state.eef_xy[1]));
 preview.forEach(p=>ctx.lineTo(px(p.predicted_xy[0]),py(p.predicted_xy[1])));
 ctx.setLineDash([8,6]);ctx.strokeStyle='#ab9bff';ctx.lineWidth=3;ctx.stroke();ctx.restore();
 // observed marker if stale
 const ob=f.observation.object_xy, trueObj=f.world.object_xy;
 if(Math.hypot(ob[0]-trueObj[0],ob[1]-trueObj[1])>.04){ctx.strokeStyle='#facd83';ctx.lineWidth=2;ctx.setLineDash([6,5]);ctx.beginPath();ctx.arc(px(ob[0]),py(ob[1]),19,0,Math.PI*2);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#e7b582';ctx.font='11px sans-serif';ctx.textAlign='left';ctx.fillText('PERCEIVED',px(ob[0])+25,py(ob[1])-14);ctx.strokeStyle='#df947a80';ctx.beginPath();ctx.moveTo(px(ob[0]),py(ob[1]));ctx.lineTo(px(trueObj[0]),py(trueObj[1]));ctx.stroke()}
 if(!episode.model_trained){ctx.save();ctx.translate(px(trueObj[0]),py(trueObj[1]));ctx.rotate(.15);ctx.shadowBlur=18;ctx.shadowColor='#f49b6166';ctx.fillStyle='#fa9e64';roundRect(ctx,-16,-16,32,32,5,true,false);ctx.shadowBlur=0;ctx.fillStyle='#ffd4a7';ctx.fillRect(-10,-10,7,7);ctx.restore()}
 if(episode.model_trained && chunk.predicted_waypoint){
  const [wx,wy]=chunk.predicted_waypoint;ctx.beginPath();ctx.arc(px(wx),py(wy),32,0,2*Math.PI);ctx.strokeStyle='#bda3ff';ctx.setLineDash([7,4]);ctx.lineWidth=3;ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle='#cfc4fc';ctx.font='700 11px sans-serif';ctx.textAlign='left';ctx.fillText('LEARNED TARGET',px(wx)+28,py(wy)-27)
 }

 const [gx,gy]=f.state.eef_xy;ctx.beginPath();ctx.arc(px(gx),py(gy),25,0,Math.PI*2);ctx.strokeStyle='#67ecdfaa';ctx.lineWidth=2;ctx.stroke();ctx.beginPath();ctx.arc(px(gx),py(gy),9,0,Math.PI*2);ctx.fillStyle='#55e5d5';ctx.fill();ctx.strokeStyle='#d5fffb';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(px(gx)-35,py(gy));ctx.lineTo(px(gx)-15,py(gy));ctx.moveTo(px(gx)+15,py(gy));ctx.lineTo(px(gx)+35,py(gy));ctx.stroke();
 ctx.fillStyle='#c2ecf0';ctx.font='700 12px ui-monospace,monospace';ctx.textAlign='left';ctx.fillText('EEF',px(gx)+21,py(gy)-24);
 ctx.fillStyle='#678294';ctx.font='11px ui-monospace,monospace';ctx.textAlign='right';ctx.fillText('x = '+fmt(gx)+'    y = '+fmt(gy),W-30,28);
}
function roundRect(ctx,x,y,w,h,r,fill,stroke){ctx.beginPath();ctx.roundRect(x,y,w,h,r);if(fill)ctx.fill();if(stroke)ctx.stroke()}
function svgLine(points,color,width=2){return `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`}
function renderSignalChart(){
 const arr=episode.frames;const W=720,H=238,L=45,R=17,T=17,B=32;
 const w=W-L-R,h=H-T-B;
 const err=arr.map(x=>x.signals.translation_error);
 const obs=arr.map(x=>episode.model_trained ? (x.signals.waypoint_grounding_error||0) : x.signals.object_observation_error);
 const ymax=Math.max(.005,...err,...obs)*1.10;
 const X=i=>L+i/(Math.max(arr.length-1,1))*w;
 const Y=v=>T+h-v/ymax*h;
 let g='';
 for(let i=0;i<5;i++){let y=T+(h*i/4);g+=`<line x1="${L}" y1="${y}" x2="${W-R}" y2="${y}" stroke="#324052" stroke-width="1"/><text x="${L-9}" y="${y+4}" fill="#8494aa" font-size="10" text-anchor="end">${fmt(ymax*(1-i/4),3)}</text>`}
 for(let i=0;i<5;i++){let x=L+i*w/4;g+=`<text x="${x}" y="${H-9}" fill="#8290a8" font-size="10" text-anchor="middle">${Math.round(i*(arr.length-1)/4)}</text>`}
 const p1=err.map((v,i)=>`${X(i)},${Y(v)}`).join(' '),p2=obs.map((v,i)=>`${X(i)},${Y(v)}`).join(' ');
 g+=svgLine(p1,'#57ddce',2.4)+svgLine(p2,'#f8b071',2.4);
 g+=`<line id="signalCursor" x1="${L}" x2="${L}" y1="${T}" y2="${T+h}" stroke="#dce8f8" opacity=".45" stroke-dasharray="4 4"/>`;
 $('signalChart').innerHTML=g;
}
function renderCompareChart(){
 const a=comparison.alignment,n=a.length,L=27,R=12,T=12,H=125,W=540;
 let max=Math.max(.11,...a.map(x=>x.state_distance))*1.12;
 const X=i=>L+i/Math.max(1,n-1)*(W-L-R);
 const Y=v=>T+(H-T-25)*(1-v/max);
 let g='';for(let i=0;i<4;i++){let y=T+i*(H-T-25)/3;g+=`<line x1="${L}" x2="${W-R}" y1="${y}" y2="${y}" stroke="#344052" stroke-width="1"/>`}
 const d=a.map((x,i)=>`${X(i)},${Y(x.state_distance)}`).join(' ');
 g+=svgLine(d,'#a996ff',3);
 const thr=Y(comparison.threshold);g+=`<line x1="${L}" x2="${W-R}" y1="${thr}" y2="${thr}" stroke="#ed879a" stroke-dasharray="5 5" opacity=".6"/><text x="${W-R}" y="${Math.max(T+10,thr-5)}" fill="#ef9eac" text-anchor="end" font-size="9">FLAG THRESHOLD</text>`;
 if(comparison.first_sustained_divergence_step!==null){const idx=comparison.first_sustained_divergence_step;g+=`<circle cx="${X(idx)}" cy="${Y(a[idx].state_distance)}" r="5" fill="#f299ab" stroke="#eac5c8"/><text x="${X(idx)+10}" y="${Y(a[idx].state_distance)-10}" fill="#ffb3bd" font-size="10">STEP ${idx}</text>`}
 for(let i=0;i<5;i++)g+=`<text x="${X(Math.round(i*(n-1)/4))}" y="${H-5}" fill="#7e8ba3" font-size="10" text-anchor="middle">${Math.round(i*(n-1)/4)}</text>`;
 $('compareChart').innerHTML=g;
}
function highlightSignals(){
 const cursor=$('signalCursor'); if(!cursor)return;
 const x=45+frameIndex/Math.max(episode.frames.length-1,1)*(720-45-17);cursor.setAttribute('x1',x);cursor.setAttribute('x2',x);
}
$('playButton').addEventListener('click',play);
$('stepBack').addEventListener('click',()=>{stop();seek(frameIndex-1)});
$('stepFwd').addEventListener('click',()=>{stop();seek(frameIndex+1)});
$('scrubber').addEventListener('input',e=>{stop();seek(Number(e.target.value))});
$('referenceSelect').addEventListener('change',changeReference);
$('downloadBtn').addEventListener('click',()=>{if(!episode)return;const blob=new Blob([JSON.stringify(episode,null,2)],{type:'application/json'});const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=episode.id+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),400);toast('Episode exported as JSON')});
$('importBtn').addEventListener('click',()=>{if(window.ROLLOUT_OFFLINE){toast('Import requires running the server version');return;}$('importInput').click()});
$('importInput').addEventListener('change',async e=>{const f=e.target.files[0];if(!f)return;try{const data=JSON.parse(await f.text());const out=await api('/api/episodes/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data})});summaries=await api('/api/episodes');$('referenceSelect').innerHTML=summaries.filter(x=>x.outcome==='success').map(x=>`<option value="${safe(x.id)}">${safe(x.title)}</option>`).join('');$('referenceSelect').value='clean';setText('runCount',String(summaries.length).padStart(2,'0'));toast('Imported '+out.id);await selectEpisode(out.id)}catch(ex){toast('Import failed: '+ex.message)}e.target.value='' });
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'||e.target.tagName==='SELECT')return;if(e.code==='Space'){e.preventDefault();play()}if(e.code==='ArrowRight'){stop();seek(frameIndex+1)}if(e.code==='ArrowLeft'){stop();seek(frameIndex-1)}});
init();
})();
