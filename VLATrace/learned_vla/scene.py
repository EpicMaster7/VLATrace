"""2D tabletop manipulation simulation and pixel-camera renderer.

The camera depicts the robot gripper, two blocks and two goal zones. Contact/grasp
are idealized; this is not rigid-body physics, MuJoCo, LIBERO or real robot data.
"""
from dataclasses import dataclass, field
from typing import Dict, Tuple
import random, math
import numpy as np
from PIL import Image, ImageDraw

COLORS={
 'red':(235,87,96), 'blue':(78,150,238),
 'green':(65,202,139),'yellow':(248,196,78)
}
COMMANDS=[(src,dst) for src in ('red','blue') for dst in ('green','yellow')]
S=40

def make_scene(seed=0):
    r=random.Random(seed)
    while True:
        red=(r.uniform(.17,.49),r.uniform(.15,.83))
        blue=(r.uniform(.17,.49),r.uniform(.15,.83))
        if math.dist(red,blue)>.21: break
    return Tabletop(
        blocks={'red':list(red),'blue':list(blue)},
        zones={'green':[r.uniform(.74,.86),r.uniform(.17,.40)],
               'yellow':[r.uniform(.74,.86),r.uniform(.60,.85)]},
        eef=[r.uniform(.09,.16),r.uniform(.07,.14)],
    )

@dataclass
class Tabletop:
    blocks: Dict[str,list]
    zones: Dict[str,list]
    eef:list
    holding: str | None = None
    released:bool = False
    terminated:bool = False
    last_grasp_success:bool = False
    # Position-control actuation in a top-down plane, with idealized grasp physics.
    def camera(self, size=S, occlusion=False):
        im=Image.new('RGB',(size,size),(20,31,43))
        d=ImageDraw.Draw(im)
        def xy(p):return (round(p[0]*(size-1)),round(p[1]*(size-1)))
        # Target bins
        for color,pos in self.zones.items():
            x,y=xy(pos);rad=max(2,int(size*.073));d.ellipse((x-rad,y-rad,x+rad,y+rad),fill=COLORS[color])
        # Colored blocks
        for color,pos in self.blocks.items():
            x,y=xy(pos);rad=max(2,int(size*.059));d.rectangle((x-rad,y-rad,x+rad,y+rad),fill=COLORS[color])
        # EEF is a hollow crosshair. The policy uses proprioception for EEF coordinates.
        x,y=xy(self.eef)
        d.ellipse((x-2,y-2,x+2,y+2),outline=(240,240,247),width=1)
        if occlusion:
            d.rectangle((size//4, size//4, 3*size//4, size//3),fill=(20,31,43))
        return np.asarray(im,dtype=np.uint8)
    def target(self, src,dst):
        return self.zones[dst] if self.holding ==src else self.blocks[src]
    def step(self, waypoint, src,dst, max_move=.060, lag=1., execute_grasp=True):
        """Move EEF toward high-level policy waypoint; close/release is a low-level primitive.

        We explicitly distinguish the learned visual waypoint from deterministic servo
        and proximity-based gripper primitives. Action execution can have lag.
        """
        old=list(self.eef)
        dx=waypoint[0]-old[0];dy=waypoint[1]-old[1]
        dis=math.hypot(dx,dy)
        scale=min(1.,max_move/(dis+1e-8))*lag
        cmd=[dx*min(1.,max_move/(dis+1e-8)),dy*min(1.,max_move/(dis+1e-8))]
        applied=[cmd[0]*lag,cmd[1]*lag]
        self.eef=[float(np.clip(old[0]+applied[0],.04,.96)),float(np.clip(old[1]+applied[1],.04,.96))]
        event=None
        self.last_grasp_success=False
        if self.holding is None:
            if execute_grasp and math.dist(self.eef,self.blocks[src]) < .077:
                self.holding=src;self.last_grasp_success=True
                event='grasp'
        else:
            self.blocks[self.holding]=list(self.eef)
            if execute_grasp and math.dist(self.eef,self.zones[dst]) < .075:
                self.holding=None;self.released=True;self.terminated=True
                event='delivered'
        return cmd,applied,event
    def success(self,src,dst):
        return self.released and math.dist(self.blocks[src],self.zones[dst]) < .08

def instruction(src,dst):
    return f'Put the {src} block in the {dst} bin.'

def target_masks(im):
    """Target class masks from *known simulator color labels* for imitation supervision.
    These labels are only used at training time, not exposed to the learned policy.
    """
    arr=im.astype(np.int16)
    masks=[]
    for color in ('red','blue','green','yellow'):
        rgb=np.asarray(COLORS[color])
        mask=(np.abs(arr-rgb).sum(axis=2)<35).astype(np.float32)
        masks.append(mask)
    return np.stack(masks,axis=0)
