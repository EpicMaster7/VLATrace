"""Create shareable, genuinely learned-policy rollouts for the existing debugger."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from learned_vla.train import load
from learned_vla.rollout import run_episode
from app.schema import validate_episode

SAMPLES=[
 (0,'red','green','nominal'),
 (0,'red','green','shift'),
 (0,'red','green','stale_camera'),
 (0,'red','green','camera_blackout'),
 (1,'blue','yellow','nominal'),
 (1,'blue','yellow','language_ablation'),
 (3,'blue','green','nominal'),
 (3,'blue','green','language_ablation'),
 (5,'blue','yellow','nominal'),
]

def generate():
    model=load(ROOT/'models/tiny_vla.pt')
    episodes=[]
    for seed,src,dst,case in SAMPLES:
        ep=run_episode(model,seed,src,dst,case,save_camera=True)
        validate_episode(ep)
        path=ROOT/'data'/f'{ep["id"]}.json'
        path.write_text(json.dumps(ep,separators=(',',':')))
        episodes.append(ep)
        print(ep['id'],ep['outcome'],len(ep['frames']),round(path.stat().st_size/1024),'KiB')
    return episodes

if __name__=='__main__':generate()
