"""Train tiny image+instruction policy on simulator-ground-truth demonstrations."""
import argparse, pathlib, time, json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .scene import make_scene,target_masks,COLORS,COMMANDS
from .model import TinyVLAPolicy, COLOR_TO_ID

def dataset(num_scenes=900,seed=110):
    rng=np.random.default_rng(seed)
    xs=[];targets=[];classes=[]
    for i in range(num_scenes):
        env=make_scene(int(rng.integers(0,10_000_000)))
        im=env.camera()
        masks=target_masks(im)
        # Each scene supports four instructions and two gripper phases.
        for color in ('red','blue','green','yellow'):
            k=COLOR_TO_ID[color]
            mask=masks[k]
            if not np.any(mask):continue
            xs.append(im.transpose(2,0,1))
            targets.append(mask/mask.sum())
            classes.append(k)
    return (torch.from_numpy(np.stack(xs).astype(np.float32)/255),
            torch.from_numpy(np.stack(targets).astype(np.float32)),
            torch.tensor(classes,dtype=torch.long))

def train(out='models/tiny_vla.pt', scenes=900, epochs=9, seed=4, batch=128, log=True):
    torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(min(4,torch.get_num_threads()))
    x,y,t=dataset(scenes,seed=seed)
    model=TinyVLAPolicy()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.0002)
    hist=[]
    n=len(t)
    for e in range(epochs):
        order=torch.randperm(n)
        total=0.
        for ids in order.split(batch):
            _,logits=model(x[ids],t[ids])
            # Cross entropy against the correct visual object mask.
            logp=F.log_softmax(logits.flatten(1),dim=1)
            loss=-(y[ids].flatten(1)*logp).sum(dim=1).mean()
            optimizer.zero_grad();loss.backward();optimizer.step()
            total+=loss.item()*len(ids)
        with torch.inference_mode():
            ix=order[:min(96,n)];xy,_=model(x[ix],t[ix]);m=y[ix]
            grid=torch.arange(m.shape[-1]).float()/(m.shape[-1]-1)
            gt=torch.stack([(m*grid[None,None,:]).sum((1,2)),(m*grid[None,:,None]).sum((1,2))],dim=1)
            mae=float((xy-gt).abs().mean())
        hist.append({'epoch':e+1,'train_ce':round(total/n,4),'train_xy_mae':round(mae,5)})
        if log:print(f'epoch {e+1:02d}/{epochs}: cross-entropy {total/n:.4f}  xy MAE {mae:.4f}',flush=True)
    out=pathlib.Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'settings':{'scenes':scenes,'epochs':epochs,'seed':seed},'history':hist},out)
    out.with_suffix('.json').write_text(json.dumps({'history':hist,'scenes':scenes,'seed':seed},indent=2))
    return model,hist

def load(path):
    ckpt=torch.load(path,map_location='cpu',weights_only=True)
    model=TinyVLAPolicy();model.load_state_dict(ckpt['state_dict']);model.eval()
    return model

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='models/tiny_vla.pt');p.add_argument('--scenes',type=int,default=900);p.add_argument('--epochs',type=int,default=9)
    a=p.parse_args();train(a.out,a.scenes,a.epochs)
