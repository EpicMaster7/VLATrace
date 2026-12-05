from pathlib import Path
import sys, io, base64, json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments'

def load(key):return json.loads((ROOT/'data'/key).read_text())
E=[load('vla_red_green_shift_0.json'),load('vla_red_green_stale_camera_0.json')]
fg=Image.new('RGB',(1210,690),(11,20,31));d=ImageDraw.Draw(fg)
for r,ep in enumerate(E):
    d.text((30,18+r*340),('FRESH CAMERA + SHIFT' if r==0 else 'FROZEN CAMERA + SHIFT'),fill=(217,237,249))
    for j,step in enumerate([5,6,10,14]):
        f=ep['frames'][step]
        raw=base64.b64decode(f['observation']['camera_png'].split(',')[1]);im=Image.open(io.BytesIO(raw)).resize((258,258),Image.Resampling.NEAREST)
        x=26+j*294;y=55+r*340
        fg.paste(im,(x,y));d.text((x,y+270),f"t={step}  waypoint={','.join(str(round(n,2)) for n in f['observation']['policy_waypoint'])}",fill=(163,178,200))
fg.save(OUT/'fresh_vs_frozen_rgb.png')

from learned_vla.train import load as load_model
from learned_vla.scene import make_scene
import torch
m=load_model(ROOT/'models/tiny_vla.pt')
scene=make_scene(100);im=scene.camera()
fig=Image.new('RGB',(940,590),(14,23,34));d=ImageDraw.Draw(fig)
for j,(a,b,hold) in enumerate([('red','green',False),('blue','green',False),('red','yellow',True)]):
 import torch.nn.functional as F
 arr=torch.from_numpy(im.copy().transpose(2,0,1)).unsqueeze(0).float()/255
 from learned_vla.model import COLOR_TO_ID
 col=b if hold else a
 with torch.no_grad():
  coords,logits=m(arr,torch.tensor([COLOR_TO_ID[col]]))
  attention=F.softmax(logits.flatten(1),dim=1).reshape(im.shape[:2]).numpy()
 heat=Image.fromarray(np.uint8(255*np.clip(attention/attention.max(),0,1)),'L').resize((270,270),Image.Resampling.NEAREST)
 heat_arr=np.asarray(heat,dtype=np.float32)/255
 rgb=np.zeros((270,270,3),dtype=np.uint8);rgb[...,0]=(90+165*heat_arr).astype('uint8');rgb[...,1]=(24+100*heat_arr).astype('uint8');rgb[...,2]=(55+60*heat_arr).astype('uint8')
 x=22+j*307;fig.paste(Image.fromarray(rgb),(x,92))
 text=f'{a} block → {b} bin' + (' · HOLDING' if hold else ' · SEEKING')
 d.text((x,42),text,fill=(218,239,249))
 d.text((x,396),f'Learned grounding: {col}',fill=(145,206,220))
 d.text((x,420),f'Prediction x={coords[0,0]:.3f}, y={coords[0,1]:.3f}',fill=(170,190,209))
fig.save(OUT/'attention_by_instruction.png')
print('Wrote fresh_vs_frozen_rgb.png, attention_by_instruction.png')
