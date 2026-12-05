"""Trajectory alignment and interpretable diagnostic metrics.

Divergence is a heuristic based on time-warp-aligned kinematics and world state;
it is not a proven cause of failure and is not model interpretability.
"""
from __future__ import annotations
from math import sqrt

def signature(f):
    s=f['state']; w=f['world']
    return [*s['eef_xy'],*w['object_xy'], float(s['holding'])]

def frame_cost(a,b):
    p,q=signature(a),signature(b)
    return sqrt(.55*((p[0]-q[0])**2+(p[1]-q[1])**2)
                +.45*((p[2]-q[2])**2+(p[3]-q[3])**2)
                +.04*(p[4]-q[4])**2)

def dtw_align(reference, query):
    """Global DTW path, O(n*m) time and memory. Explicitly demo-scale."""
    a,b=reference['frames'],query['frames']
    if not a or not b:
        raise ValueError('Both episodes must contain frames')
    n,m=len(a),len(b)
    table=[[float('inf')]*(m+1) for _ in range(n+1)]
    table[0][0]=0.
    for i in range(1,n+1):
        for j in range(1,m+1):
            table[i][j] = frame_cost(a[i-1],b[j-1]) + min(
                table[i-1][j],table[i][j-1],table[i-1][j-1])
    i,j=n,m
    path=[]
    while i>0 and j>0:
        path.append([i-1,j-1])
        choices=[(table[i-1][j-1],i-1,j-1),
                 (table[i-1][j],i-1,j),
                 (table[i][j-1],i,j-1)]
        _,i,j=min(choices,key=lambda item:item[0])
    while i>0:
        i-=1; path.append([i,0])
    while j>0:
        j-=1; path.append([0,j])
    path.reverse()
    mapping={}
    for ai,bj in path:
        mapping.setdefault(bj,[]).append(ai)
    aligned=[]
    for bj in range(m):
        ai=round(sum(mapping[bj])/len(mapping[bj])) if bj in mapping else 0
        aligned.append({'query_step':bj,'reference_step':ai,
                        'state_distance':round(frame_cost(a[ai],b[bj]),5)})
    # first sustained high-dist gap, not alleged physical root cause
    divergence=None
    for j in range(len(aligned)-2):
        if all(aligned[k]['state_distance']>.085 for k in range(j,j+3)):
            divergence=j
            break
    error=sum(x['state_distance'] for x in aligned)/m
    return {'reference_id':reference['id'],'query_id':query['id'],
            'method':'DTW over end-effector, true object XY and holding state',
            'alignment':aligned, 'dtw_path':path,
            'mean_aligned_distance':round(error,5),
            'first_sustained_divergence_step':divergence,
            'threshold':.085,
            'caveat':'DTW alignment and threshold are illustrative heuristics, not causal attribution.'}

def diagnostics(episode):
    frames=episode['frames']
    if not frames:
        return []
    action_gaps=[f['signals']['translation_error'] for f in frames]
    vision_gaps=[f['signals']['object_observation_error'] for f in frames]
    grip_mismatch=[f['signals']['grasp_state_mismatch'] for f in frames]
    report=[]
    if episode.get('model_trained'):
        grounding=[f['signals'].get('waypoint_grounding_error',0) for f in frames]
        if max(grounding)>.085:
            report.append({'kind':'warning','title':'Learned waypoint differs from target',
                           'detail':'RGB+language policy selected a waypoint over 0.085 normalized units from the simulator target. Ground-truth comparison is available only in simulation.',
                           'first_step':next(i for i,v in enumerate(grounding) if v>.085)})
        if episode['injected_fault']=='stale_camera':
            report.append({'kind':'warning','title':'Frozen policy camera after object displacement',
                           'detail':'Camera input is held at the pre-shift image from step 5; later predictions cannot localize the new object position.',
                           'first_step':6})
        if episode['injected_fault']=='language_ablation':
            report.append({'kind':'warning','title':'Instruction substitution (ablation)',
                           'detail':'The policy receives a fixed red-to-green instruction rather than the user task. This tests language conditioning.',
                           'first_step':0})
        if episode['injected_fault']=='camera_blackout':
            report.append({'kind':'warning','title':'Visual input removed (ablation)',
                           'detail':'The policy sees an empty RGB field; it cannot ground the requested object or destination.',
                           'first_step':0})
    if max(vision_gaps)>.06:
        report.append({'kind':'warning','title':'Observation / world mismatch',
                       'detail':'Observed target location deviates from the simulated true object location.',
                       'first_step':next(i for i,v in enumerate(vision_gaps) if v>.06)})
    if max(action_gaps)>.005:
        report.append({'kind':'warning','title':'Command / execution mismatch',
                       'detail':'Applied displacement is smaller or different than the queued policy action.',
                       'first_step':next(i for i,v in enumerate(action_gaps) if v>.005)})
    if any(grip_mismatch):
        report.append({'kind':'warning','title':'Planned / actual grasp mismatch',
                       'detail':'Predicted holding state differs from the environment holding state.',
                       'first_step':next(i for i,v in enumerate(grip_mismatch) if v)})
    if episode['outcome']=='failure':
        report.append({'kind':'warning','title':'Task unsuccessful',
                       'detail':'Episode ended without the object being released inside the target.',
                       'first_step':len(frames)-1})
    if not report:
        report.append({'kind':'success','title':'No flagged anomalies',
                       'detail':'This synthetic run completed without the specific checks firing.',
                       'first_step':0})
    return report
