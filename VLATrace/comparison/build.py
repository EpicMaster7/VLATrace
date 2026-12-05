import zipfile, json, html, re, numpy as np, shutil, os
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser(description="Build VLATrace offline four-run comparison from the source traces")
parser.add_argument('--portable',type=Path,default=Path('datasets/portable_followup_traces.zip'))
parser.add_argument('--template',type=Path,default=Path('comparison/compare_template.html'))
parser.add_argument('--output',type=Path,default=Path('build'))
args=parser.parse_args()
base=args.output; base.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(args.portable) as z:
  d={int(name.split('seed')[-1].split('.')[0]):json.loads(z.read(name)) for name in z.namelist()}
d[1000] = json.loads(Path('datasets/portable_seed1000.json').read_text())
# Preserve success and failure as the initial paired comparison
ordered=[d[i] for i in [1001,1003,1002,1000]]
template=args.template.read_text()
template=template.replace('<title>RolloutLab · SmolVLA Episode Comparison</title>', '<title>RolloutLab · Real SmolVLA Failure Investigation</title>')
template=template.replace('<h1>Episode comparison & failure investigation</h1>', '<h1>Real SmolVLA: success vs. failure</h1>')
template=template.replace('One verified rollout loaded. Import a second independently recorded episode to unlock comparison.', 'Four genuine task-0 episodes: 3 successes and 1 failure. Start with seed 1001 vs seed 1003, then compare other successful runs.')
template=template.replace('<div><button id="play">Play</button> <button id="reset">Reset</button></div>', '<div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap"><span class="muted" style="font-size:12px">Alignment</span><select id="alignment"><option value="time">Same timestep</option><option value="dtw">DTW (trajectory)</option></select><button id="jump">Jump to 0.10 separation</button><button id="play">Play</button> <button id="reset">Reset</button></div>')
template=template.replace('<div class="banner callout"><strong>Interpretation:</strong>', '<div class="banner callout"><strong>Experimental result:</strong> 1000/1001/1002 succeed; 1003 reaches 280 steps without success. The failed camera recording shows the arm operating on the right side of the table rather than completing the basket placement. This is an observation, not a verified causal diagnosis. <strong>Interpretation:</strong>')
template=template.replace('comparison alignment uses dynamic time warping (DTW) over the first three recorded end-effector state dimensions.', 'comparison uses same-timestep indexing by default; optional DTW aligns the first three recorded state channels, which are position-like but not independently calibrated here.')
template=template.replace('State/action differences are measured on dataset-native units.', 'State/action differences are measured on dataset-native units. The 0.10 jump threshold is a diagnostic heuristic on Euclidean separation of state channels 0–2 (not a calibrated anomaly alarm).')
template=template.replace('Real SmolVLA recordings loaded. The reference timeline maps to the comparison by end-effector DTW alignment.', 'Real SmolVLA recordings loaded. Compare by matching simulation time or optional DTW-aligned robot-state trajectories.')
# Default time-aligned, but if DTW selected use DTW mapping
# JS literal exact replacements
assert 'let k=other?align.match[idx]:null;' in template
template=template.replace('let k=other?align.match[idx]:null;', "let k=other?($('alignment').value==='dtw'?align.match[idx]:Math.min(idx,other.frames.length-1)):null;")
template=template.replace("other?'↔ '+other.frames[k].timestamp.toFixed(2)+'s (aligned)'", "other?'↔ '+other.frames[k].timestamp.toFixed(2)+'s ('+($('alignment').value==='dtw'?'DTW':'same step')+')'")
# display mode switch and jump
marker="$('scrub').oninput=()=>{idx=Number($('scrub').value);update()};"
assert marker in template
template=template.replace(marker,marker+"$('alignment').onchange=update;$('jump').onclick=()=>{let r=runs[ri],t=runs[ti];if(!r||!t)return;let n=Math.min(r.frames.length,t.frames.length);let found=-1;for(let i=0;i<n;i++){let x=r.frames[i].state,y=t.frames[i].state,dist=Math.hypot(x[0]-y[0],x[1]-y[1],x[2]-y[2]);if(dist>0.1){found=i;break}}if(found>=0){$('alignment').value='time';idx=found;update()}else alert('No 0.10 separation between these runs at equal timesteps.');};")
# highlight real data
assert '<!-- EMBEDDED_EPISODES -->' in template
raw=json.dumps(ordered,separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
template=template.replace('<!-- EMBEDDED_EPISODES -->','<script id="episodes" type="application/json">'+raw+'</script>')
htmlpath=base/'RolloutLab_Real_Failure_Comparison.html'
htmlpath.write_text(template,encoding='utf-8')
print('HTML file',htmlpath,'MB',htmlpath.stat().st_size/1e6)
# trajectory state plot (same timestep) - make two plots independent
fig,ax=plt.subplots(figsize=(10,4.5))
for s in [1000,1001,1002,1003]:
 f=d[s]['frames']; t=[x['timestamp'] for x in f]; y=[x['state'][1] for x in f]
 ax.plot(t,y,label=f'Seed {s} — {d[s]["outcome"]}')
ax.set_xlabel('Simulated episode time (s)');ax.set_ylabel('Recorded state channel 1 (dataset-native)')
ax.set_title('Same-task trajectories: failed run separates from successes');ax.legend(loc='best');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(base/'state_channel_1_comparison.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4.5))
for seed in [1002,1003]:
 a=np.array([x['state'][:3] for x in d[1001]['frames']]);b=np.array([x['state'][:3] for x in d[seed]['frames']]);n=min(len(a),len(b));dist=np.linalg.norm(a[:n]-b[:n],axis=1)
 ax.plot(np.arange(n)/20,dist,label=f'1001 success vs {seed} ({d[seed]["outcome"]})')
ax.axhline(.1,ls='--',alpha=.6,label='0.10 heuristic threshold')
ax.set_xlabel('Time at equal frame index (s)');ax.set_ylabel('Euclidean difference: state channels 0–2')
ax.set_title('Early trajectory separation: descriptive, not causal');ax.legend();ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(base/'trajectory_separation.png',dpi=150);plt.close(fig)
# JSON metrics
records=[]
for seed in [1000,1001,1002,1003]:
 ep=d[seed];fs=ep['frames'];records.append({'seed':seed,'outcome':ep['outcome'],'frames':len(fs),'duration_sec':round(fs[-1]['timestamp'],2),'reward_at_end':fs[-1]['reward'],'task':ep['task']})
(base/'episode_summary.json').write_text(json.dumps(records,indent=2))
# audit one-to-one portable vs source for follow-up
with zipfile.ZipFile('datasets/followup_seeds1001_1003.zip') as z:
 for s in [1001,1002,1003]:
  prefix=f'rolloutlab_followup/libero_object_task0_seed{s}'
  info=json.loads(z.read(prefix+'/eval_info.json'))
  met=info['per_task'][0]['metrics']['per_episode'][0]
  assert bool(met['success'])==(d[s]['outcome']=='success')
  assert len(d[s]['frames'])>0
print('VALIDATED',records)
