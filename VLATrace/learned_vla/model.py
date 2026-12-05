"""Tiny trained image+instruction conditioned visual action selector.

Image RGB -> convolutional visual features, instruction/color tokens + holding
state -> query embedding, dot product -> spatial action-goal distribution.
The visual waypoint is learned; servo/grasp execution remains scripted.
"""
import torch
from torch import nn
import torch.nn.functional as F
from .scene import S

COLOR_TO_ID={'red':0,'blue':1,'green':2,'yellow':3}

class TinyVLAPolicy(nn.Module):
    def __init__(self, hidden=24):
        super().__init__()
        self.visual=nn.Sequential(
            nn.Conv2d(3,hidden,1),nn.GELU(),
            nn.Conv2d(hidden,hidden,1),nn.GELU(),
            nn.Conv2d(hidden,hidden,1),nn.GELU(),
        )
        self.tokens=nn.Embedding(4,hidden)
        self.log_scale=nn.Parameter(torch.tensor(1.0))
    def logits(self,images,selected_token):
        feat=self.visual(images)
        query=self.tokens(selected_token)
        return (feat*query[:,:,None,None]).sum(dim=1)*self.log_scale.exp()
    def forward(self,images,selected_token):
        logits=self.logits(images,selected_token)
        weight=F.softmax(logits.flatten(1),dim=1).view_as(logits)
        h,w=logits.shape[-2:]
        coords=torch.linspace(0,1,w,device=images.device)
        ys=torch.linspace(0,1,h,device=images.device)
        x=(weight*coords[None,None,:]).sum(dim=(1,2))
        y=(weight*ys[None,:,None]).sum(dim=(1,2))
        return torch.stack((x,y),dim=1), logits
    @torch.inference_mode()
    def waypoint(self,im,src,dst,holding,device='cpu'):
        import numpy as np
        token=COLOR_TO_ID[dst if holding==src else src]
        x=torch.from_numpy(np.ascontiguousarray(im.transpose(2,0,1))).unsqueeze(0).float().to(device)/255
        xy,lg=self(x,torch.tensor([token],device=device))
        return xy[0].cpu().tolist(),float(F.softmax(lg.reshape(1,-1),dim=1).max().item())
