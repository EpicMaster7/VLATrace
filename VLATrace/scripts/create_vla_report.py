"""Reproducible report and figures for the learned RGB-language waypoint experiments."""
from pathlib import Path
import json,csv,math,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw,ImageFont
from learned_vla.train import load
from learned_vla.scene import make_scene,COLORS

exp=ROOT/'experiments';exp.mkdir(exist_ok=True)
data=json.loads((exp/'eval_32.json').read_text())
conds=['nominal','shift','stale_camera','language_ablation','camera_blackout','lag']
labels=['Nominal','Object moved / fresh image','Frozen camera','Wrong instruction','No visual input','Actuator lag']

def wilson(k,n,z=1.96):
 p=k/n;d=1+z*z/n
 c=(p+z*z/(2*n))/d
 h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return c-h,c+h
summary=[]
for name,label in zip(conds,labels):
 rows=[r for r in data if r['case']==name];k=sum(r['success'] for r in rows);n=len(rows)
 lo,hi=wilson(k,n)
 summary.append({'condition':name,'label':label,'successes':k,'trials':n,'success_rate':round(k/n,4),
   'ci95_low':round(lo,4),'ci95_high':round(hi,4),
   'mean_steps':round(sum(r['steps'] for r in rows)/n,2)})
with (exp/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)

# Success bar chart with Wilson intervals
fig,ax=plt.subplots(figsize=(11.3,5.0),dpi=180)
plt.rcParams.update({'font.size':11})
y=np.arange(len(summary))
vals=np.array([s['success_rate']*100 for s in summary])
errs=np.array([[ (s['success_rate']-s['ci95_low'])*100 for s in summary],
               [(s['ci95_high']-s['success_rate'])*100 for s in summary]])
bars=ax.barh(y,vals,color=['#2da892','#2da892','#e5964c','#df7070','#df7070','#739db1'],height=.68)
ax.errorbar(vals,y,xerr=errs,color='#e7edf2',capsize=4,fmt='none',lw=1.1)
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlim(0,116)
ax.set_xlabel('Task success across 32 deterministic trial seeds (%)')
ax.set_title('Tiny RGB+language policy: controlled ablations',loc='left',fontweight='bold',fontsize=16,pad=18)
for i,v in enumerate(vals):ax.text(min(111,v+4),i,f'{int(v)}%',va='center',fontsize=11,fontweight='bold')
ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(exp/'success_rates.png',bbox_inches='tight');plt.close(fig)

# Same camera, four language queries: what pixels does learned policy select?
m=load(ROOT/'models/tiny_vla.pt')
scene=make_scene(100)
raw=Image.fromarray(scene.camera()).resize((320,320),Image.Resampling.NEAREST)
labels2=[('red','green',False),('blue','green',False),('red','yellow',True),('blue','yellow',True)]
montage=Image.new('RGB',(1360,510),(14,24,36));d=ImageDraw.Draw(montage)
for i,(src,dst,held) in enumerate(labels2):
    view=raw.copy();pen=ImageDraw.Draw(view)
    wp,cf=m.waypoint(scene.camera(),src,dst,src if held else None)
    x,y=int(wp[0]*319),int(wp[1]*319)
    pen.ellipse((x-12,y-12,x+12,y+12),outline=(255,246,246),width=4)
    pen.line((x-18,y,x+18,y),fill=(255,246,246),width=2)
    pen.line((x,y-18,x,y+18),fill=(255,246,246),width=2)
    xx=17+i*339
    montage.paste(view,(xx,70))
    text=f'{src} → {dst} | '+('HOLDING' if held else 'SEEKING')
    d.text((xx,22),text,fill=(235,243,246))
    d.text((xx,409),f'predicted waypoint: ({wp[0]:.3f}, {wp[1]:.3f})',fill=(153,210,230))
    d.text((xx,442),f'ground truth: {scene.zones[dst] if held else scene.blocks[src]}',fill=(165,176,194))
montage.save(exp/'language_grounding.png')

# Typical failed/fresh trajectories (same task + seed)
a=json.loads((ROOT/'data/vla_red_green_shift_0.json').read_text())
b=json.loads((ROOT/'data/vla_red_green_stale_camera_0.json').read_text())
fig,ax=plt.subplots(figsize=(8.2,6.0),dpi=180)
for e,c,l in [(a,'#19a995','Fresh camera: success'),(b,'#e57b63','Frozen camera: failure')]:
 path=np.array([f['state']['eef_xy'] for f in e['frames']]);ax.plot(path[:,0],path[:,1],color=c,lw=2.8,label=l,alpha=.88)
 ax.scatter(path[-1,0],path[-1,1],color=c,s=65)
obj=a['frames'][8]['world']['object_xy'];goal=a['frames'][8]['world']['target_xy']
ax.scatter(*obj,s=180,marker='s',c='#df6268',edgecolors='#eeeeee',label='Shifted block')
ax.scatter(*goal,s=180,marker='o',c='#68c997',edgecolors='#eeeeee',label='Target bin')
ax.set_xlim(0,1);ax.set_ylim(1,0);ax.set_aspect('equal');ax.grid(alpha=.18)
ax.set_title('Same manipulation, different camera freshness',loc='left',fontsize=15,fontweight='bold')
ax.legend(loc='lower left',fontsize=9)
fig.tight_layout();fig.savefig(exp/'paired_trajectories.png',bbox_inches='tight');plt.close(fig)

history=json.loads((ROOT/'models/tiny_vla.json').read_text())['history']
fig,ax=plt.subplots(figsize=(7.7,4.1),dpi=180)
ax.plot([h['epoch'] for h in history],[h['train_ce'] for h in history],color='#298cbe',marker='o',lw=2)
ax.set_xlabel('Epoch');ax.set_ylabel('Supervised spatial cross-entropy');ax.set_title('Training convergence (450 generated scenes)',fontweight='bold',loc='left')
ax.grid(alpha=.18);fig.tight_layout();fig.savefig(exp/'train_curve.png',bbox_inches='tight');plt.close(fig)

# Plain, citable result narrative for presentation.
with (exp/'REPORT.md').open('w') as f:
 f.write('''# Learned policy evaluation report\n\n''')
 f.write('''**Environment:** custom 2D tabletop manipulation simulation with rendered 40×40 RGB images, two movable colored blocks, two target bins, idealized proximity grasps and a deterministic XY servo. Not MuJoCo/LIBERO.\n\n''')
 f.write('''**Policy:** supervised, tiny CNN spatial selector conditioned on an instruction token and gripper holding state. It predicts a target waypoint; script-controlled servo and grasp convert the waypoint into action chunks. Not a pretrained general-purpose VLA and not end-to-end learned motor control.\n\n''')
 f.write('''**Training:** 450 randomly generated scenes × 4 color targets = 1,800 labeled images/target pairs; 6 epochs; no external dataset; seed 4. Success criteria: release requested block in requested bin within 62 control steps. Evaluated on 32 fresh deterministic scene seeds per condition, four source/destination combinations.\n\n''')
 f.write('| Perturbation | Successes / 32 | Success rate | Wilson 95% CI |\n|---|---:|---:|---:|\n')
 for s in summary:f.write(f"| {s['label']} | {s['successes']}/32 | {s['success_rate']:.0%} | {s['ci95_low']:.0%}–{s['ci95_high']:.0%} |\n")
 f.write('''\n**Interpretation:** Removing the camera or substituting the language instruction reduces task performance, showing the trained waypoint model uses the visual and task modalities. Frozen camera input following an object displacement causes failures despite successful fresh-camera runs. All rates are illustrative, depend on easy task design and idealized low-level control, and cannot be compared to LIBERO or real-robot results.\n''')
print('Wrote metrics and figures to',exp)
print('Model parameters:',sum(p.numel() for p in m.parameters()))
for v in summary: print(v['label'],f"{v['successes']}/{v['trials']}")
