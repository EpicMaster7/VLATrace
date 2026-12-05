"""Deterministic 2D *synthetic* robot task generator.

This is a kinematic toy environment and a handwritten chunked controller.
It is NOT a vision-language-action model, a trained policy, or a physics simulator.
The exported schema deliberately distinguishes observed state, world state, action
plans and applied motions so real policy adapters can be implemented later.
"""
from __future__ import annotations
import json, math, random
from pathlib import Path

HORIZON = 8
FPS = 12
STEP = 0.034
START = (0.13, 0.14)
OBJECT = (0.32, 0.47)
TRAY = (0.79, 0.75)

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def vector_to(a, b, step=STEP):
    dx, dy = b[0] - a[0], b[1] - a[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-9: return [0.0, 0.0]
    scale = min(1.0, step / norm)
    return [dx * scale, dy * scale]

def plan_chunk(p, obj, tray, holding, grip, horizon=HORIZON):
    """Controller predicts its own future states with idealized motion/grasp."""
    predicted = []
    q = list(p)
    has_obj = holding
    closed = grip
    delivered = False
    for k in range(horizon):
        if delivered:
            motion = [0.0, 0.0]
            mode = 'done'
            closed = False
        elif not has_obj:
            if distance(q, obj) <= .039:
                motion = [0.0, 0.0]
                closed = True
                has_obj = True  # prediction assumes observed object position is correct
                mode = 'grasp'
            else:
                motion = vector_to(q, obj)
                closed = False
                mode = 'approach'
        elif distance(q, tray) <= .046:
            motion = [0.0, 0.0]
            closed = False
            has_obj = False
            delivered = True
            mode = 'release'
        else:
            motion = vector_to(q, tray)
            closed = True
            mode = 'transport'
        q = [min(.96, max(.04, q[j] + motion[j])) for j in (0,1)]
        predicted.append({'offset': k, 'command': [round(v, 5) for v in motion],
                          'grip': int(closed), 'predicted_xy': [round(v,5) for v in q],
                          'predicted_holding': has_obj, 'mode': mode})
    return predicted

def make_episode(eid, name, fault='none', seed=2, max_steps=49, control_step=STEP):
    rng = random.Random(seed)
    p = list(START)
    obj = list(OBJECT)
    holding = False
    grip = False
    delivered = False
    chunks, frames, events = [], [], []
    active = []
    origin = -1
    stale_anchor = list(OBJECT)
    injected = False
    last_mode = None
    for t in range(max_steps):
        # Actual environment perturbation: the policy's *observation* can lag ground truth.
        if fault in ('object_shift', 'object_shift_recovered') and t == 9:
            obj[0] += .15
            obj[1] += .045
            injected = True
            events.append({'step':t,'type':'fault','message':('Object unexpectedly shifted; observation refreshed and controller replanned.' if fault == 'object_shift_recovered' else 'Object unexpectedly shifted; policy perception remains stale.')})
            if fault == 'object_shift_recovered':
                active = []  # invalidate queued action chunk on a fresh observation
        perceived_obj = list(stale_anchor) if fault == 'object_shift' else list(obj)
        if not active:
            origin = t
            active = plan_chunk(p, perceived_obj, list(TRAY), holding, grip,
                                HORIZON)
            chunks.append({'id': len(chunks), 'start_step':t,
                           'observed_object_xy':[round(v,5) for v in perceived_obj],
                           'predictions':active})
            events.append({'step':t,'type':'plan','message':f'Policy replanned {HORIZON}-step action chunk.'})
        slot = t - origin
        pred = active[slot]
        command = list(pred['command'])
        next_grip = bool(pred['grip'])
        power = 1.0
        if fault == 'actuator_lag' and t >= 20:
            power = .29
            if t == 20:
                injected = True
                events.append({'step':t,'type':'fault','message':'Actuator under-delivery injected: 29% of commanded translation.'})
        # small, deterministic actuation noise for non-reference success episodes
        if fault == 'noise':
            power = max(.7, min(1.1, 1 + rng.gauss(0, .035)))
        move = [round(command[j]*power, 5) for j in (0,1)]
        p = [min(.96,max(.04,p[j] + move[j])) for j in (0,1)]
        if next_grip and not grip and not holding:
            if distance(p,obj) < .067:
                holding = True
                events.append({'step':t,'type':'success','message':'Grasp succeeded; object attached to gripper.'})
            else:
                events.append({'step':t,'type':'warning','message':'Grasp missed: observed object position differed from world state.'})
        if holding:
            obj = list(p)
        if not next_grip and grip and holding:
            holding = False
            if distance(obj,TRAY) <= .065:
                delivered = True
                events.append({'step':t,'type':'success','message':'Object released inside target tray.'})
            else:
                events.append({'step':t,'type':'warning','message':'Object released outside target tray.'})
        grip = next_grip
        state = {'eef_xy':[round(v,5) for v in p], 'gripper_closed':int(grip),'holding':holding}
        frame = {
            'step':t, 'timestamp': round(t/FPS,4), 'state':state,
            'observation':{'object_xy':[round(v,5) for v in perceived_obj],
                           'language_instruction':'Place the red block into the blue tray.'},
            'world':{'object_xy':[round(v,5) for v in obj], 'target_xy':list(TRAY)},
            'action':{'predicted':[round(v,5) for v in command],
                      'executed':move,'gripper_command':int(grip),
                      'chunk_id':len(chunks)-1, 'chunk_offset':slot,
                      'expected_eef_xy':pred['predicted_xy'],
                      'predicted_holding':pred['predicted_holding'],
                      'mode':pred['mode']},
            'signals':{'translation_error':round(distance(command,move),6),
                       'object_observation_error':round(distance(perceived_obj,obj) if not holding else 0,6),
                       'grasp_state_mismatch':int(pred['predicted_holding']!=holding),
                       'distance_to_target':round(distance(p,TRAY),5)}
        }
        frames.append(frame)
        if pred['mode'] != last_mode:
            if pred['mode'] in ('approach','grasp','transport','release'):
                events.append({'step':t,'type':'phase','message':'Controller phase: '+pred['mode']})
            last_mode=pred['mode']
        if slot == len(active)-1: active=[]
        if delivered:
            # Stop after release, while keeping record of task success.
            break
    if not delivered:
        events.append({'step':len(frames)-1,'type':'warning','message':'Episode timed out without successful delivery.'})
    mean_gap=sum(f['signals']['translation_error'] for f in frames)/len(frames)
    max_obs=max(f['signals']['object_observation_error'] for f in frames)
    return {
        'schema_version':'0.1-demo', 'id':eid,'title':name,
        'source':'synthetic_2d', 'synthetic':True,
        'policy':'handwritten_chunked_controller (NOT VLA)',
        'task':'Place the red block into the blue tray.',
        'outcome':'success' if delivered else 'failure',
        'injected_fault':fault, 'fps':FPS, 'chunk_horizon':HORIZON,
        'dimensions':['x','y'], 'action_units':'normalized XY displacement / step',
        'summary':{'steps':len(frames),'duration_sec':round(len(frames)/FPS,2),
                   'chunks':len(chunks), 'mean_action_gap':round(mean_gap,5),
                   'max_observation_gap':round(max_obs,5)},
        'frames':frames,'chunks':chunks,'events':events}

def generate_all(output_dir):
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    specs=[('clean','Nominal pick-and-place','none',2,49),
           ('repeat','Repeat trial · slight noise','noise',6,49),
           ('shift','Failure · stale perception','object_shift',3,49),
           ('lag','Failure · actuator lag','actuator_lag',2,49),
           ('recovery','Recovery · refreshed perception','object_shift_recovered',3,49)]
    episodes=[]
    for eid,title,fault,seed,limit in specs:
        epi=make_episode(eid,title,fault,seed,limit)
        (out/f'{eid}.json').write_text(json.dumps(epi,indent=2))
        episodes.append(epi)
    return episodes

if __name__ == '__main__':
    for ep in generate_all(Path(__file__).resolve().parents[1]/'data'):
        print(ep['id'],ep['outcome'],ep['summary'])
