"""Lightweight validation for the v0.1 JSON demonstration episode contract."""
from __future__ import annotations

def _xy(value):
    return isinstance(value,list) and len(value)==2 and all(isinstance(n,(int,float)) for n in value)

def validate_episode(ep):
    if not isinstance(ep,dict): raise ValueError('Episode must be a JSON object')
    for k in ('id','title','task','frames','chunks','events','outcome'):
        if k not in ep: raise ValueError(f'Missing key: {k}')
    if not isinstance(ep['id'],str) or not (1<=len(ep['id'])<=80): raise ValueError('Invalid episode id')
    if ep['outcome'] not in ('success','failure'): raise ValueError('Invalid outcome')
    if not isinstance(ep['frames'],list) or not 1<=len(ep['frames'])<=20000: raise ValueError('Expected 1–20000 frames')
    last=-1
    for i,frame in enumerate(ep['frames']):
        if not isinstance(frame,dict): raise ValueError(f'Frame {i}: invalid object')
        if not isinstance(frame.get('step'),int) or frame['step']<=last: raise ValueError('Frames must have increasing integer steps')
        last=frame['step']
        for path in [('state','eef_xy'),('world','object_xy'),('world','target_xy'),('action','predicted'),('action','executed')]:
            if not _xy(frame.get(path[0],{}).get(path[1])): raise ValueError(f'Frame {i}: missing or invalid {path}')
        if not isinstance(frame.get('timestamp'),(int,float)): raise ValueError('Missing timestamp')
    if not isinstance(ep['chunks'],list) or not isinstance(ep['events'],list): raise ValueError('Chunks/events must be arrays')
    return True
