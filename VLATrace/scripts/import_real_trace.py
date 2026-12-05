"""Strict adapter from explicit recorded 7D/8D robot traces to v0.1 RolloutLab schema.

Use only with genuine recorded values. It never invents missing next states or
executed action vectors. Full dimensions remain under `robot` in each frame;
the existing 2D viewer displays XY projections only. Untested on real LIBERO.
"""
from __future__ import annotations
import argparse,json,math,pathlib
from app.schema import validate_episode


def convert(trace):
    required=['instruction','frames','success','source','target_xy']
    for k in required:
        if k not in trace:raise ValueError('Missing '+k)
    frames=[];chunks=[];events=[]
    input_frames=trace['frames']
    if not input_frames:raise ValueError('No frames')
    for i,f in enumerate(input_frames):
        for key in ('timestamp','state','next_state','action','commanded_eef_delta_xy','object_xy'):
            if key not in f: raise ValueError(f'Frame {i}: missing {key}')
        state,next_state,action=f['state'],f['next_state'],f['action']
        if len(state)<2 or len(next_state)<2 or len(action)<2:
            raise ValueError('At least two motion dimensions required')
        # This delta must already be transformed from policy-action units into
        # the same Cartesian XY units as the simulator state. Never infer it.
        predicted=list(map(float,f['commanded_eef_delta_xy']))
        if len(predicted)!=2:raise ValueError('commanded_eef_delta_xy must be length 2')
        executed=[float(next_state[j]-state[j]) for j in (0,1)]
        # Only plotting x,y, not claiming action (relative controller units)
        # and executed state-space displacement share normalized units.
        frame={
          'step':i,'timestamp':float(f['timestamp']),
          'state':{'eef_xy':list(map(float,state[:2])),'gripper_closed':0,
                   'holding':bool(f.get('holding',False))},
          'observation':{'object_xy':list(map(float,f['object_xy'])),
                          'language_instruction':trace['instruction'],
                          'camera_file':f.get('camera_file')},
          'world':{'object_xy':list(map(float,f['object_xy'])),
                   'target_xy':list(map(float,trace.get('target_xy',state[:2])))},
          'action':{'predicted':predicted,'executed':executed,
                    'gripper_command':int(action[-1]>.0) if len(action)>2 else 0,
                    'chunk_id':i,'chunk_offset':0,
                    'expected_eef_xy':[float(state[0]+predicted[0]),float(state[1]+predicted[1])],
                    'predicted_holding':bool(f.get('holding',False)),'mode':'policy'},
          'signals':{'translation_error':math.dist(predicted,executed),
                     'object_observation_error':0.0,'grasp_state_mismatch':0,
                     'distance_to_target':0.0},
          'robot':{'state_vector':list(map(float,state)),
                   'next_state_vector':list(map(float,next_state)),
                   'policy_action_vector':list(map(float,action)),
                   'action_units':trace.get('action_units','unspecified / not normalized')}
        }
        frames.append(frame)
        chunks.append({'id':i,'start_step':i,'predictions':[{'offset':0,'command':predicted,
                     'grip':int(action[-1]>0),'predicted_xy':frame['action']['expected_eef_xy'],
                     'predicted_holding':False,'mode':'policy'}]})
    e={'id':trace.get('id','imported_policy_trace'),'schema_version':'external-xy-projection-v1',
       'title':trace.get('title','External policy trace'),
       'source':trace['source'],'synthetic':trace.get('synthetic',False),
       'policy':trace.get('policy','external checkpoint'),
       'task':trace['instruction'],'outcome':'success' if trace['success'] else 'failure',
       'injected_fault':trace.get('fault','none'),'fps':trace.get('fps',10),
       'chunk_horizon':1,'dimensions':['x','y'],
       'action_units':'measured Cartesian XY units per timestep, provided by external export',
       'summary':{'steps':len(frames),'duration_sec':frames[-1]['timestamp'],
                  'chunks':len(chunks),'mean_action_gap':sum(f['signals']['translation_error'] for f in frames)/len(frames),
                  'max_observation_gap':0.0},
       'frames':frames,'chunks':chunks,'events':events,
       'projection_warning':'Only XY coordinates are projected; full state/actions retained under robot. Exporter must supply commanded_eef_delta_xy in state coordinates, otherwise conversion refuses input.'}
    validate_episode(e)
    return e

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output');a=p.parse_args()
    data=json.loads(pathlib.Path(a.input).read_text())
    pathlib.Path(a.output).write_text(json.dumps(convert(data),indent=2))
