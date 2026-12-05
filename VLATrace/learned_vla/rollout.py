"""Evaluate tiny learned VLA waypoint policy, record reproducible rollouts."""
import argparse,json,math,io,base64,pathlib
import numpy as np
from PIL import Image
from .scene import make_scene, instruction
from .train import load

FPS=10

def run_episode(model,seed,src='red',dst='green',case='nominal',chunk_horizon=4,max_steps=62,save_camera=True):
    scene=make_scene(seed)
    frames=[];chunks=[];events=[]
    active=[];index=0;last_prediction=None; frozen_camera=None; camera_at_replan=None
    # A perturbation changes an observed object's actual position mid-run.
    for t in range(max_steps):
        if t==6 and case in ('shift','stale_camera','long_chunk'):
            scene.blocks[src][1]=float(np.clip(scene.blocks[src][1]+.15,.08,.91))
            events.append({'step':t,'type':'fault','message':'Selected block moved +0.15 vertically after plan began.'})
        im=scene.camera(occlusion=(case=='occlusion'))
        if case=='stale_camera':
            if t==5: frozen_camera=im.copy()
            if t>=6 and frozen_camera is not None: im=frozen_camera.copy()
        if case=='camera_blackout':
            im=np.full_like(im,(20,31,43))
        if not active:
            # Control experiment: replace the language instruction sent to the policy,
            # while task success is still judged against the actual instruction.
            observed_src,observed_dst=(('red','green') if case=='language_ablation' else (src,dst))
            selected,conf=model.waypoint(im,observed_src,observed_dst,scene.holding)
            last_prediction=selected
            start=t
            # The learned policy predicts a visual waypoint. The explicit low-level
            # servo turns it into the next chunk of relative XY actions.
            q=list(scene.eef)
            active=[]
            for k in range(chunk_horizon):
                dx=selected[0]-q[0];dy=selected[1]-q[1];dist=math.hypot(dx,dy)
                factor=min(1,.06/(dist+1e-8))
                move=[dx*factor,dy*factor]
                q=[q[0]+move[0],q[1]+move[1]]
                active.append({'offset':k,'command':[round(v,5) for v in move],
                    'grip':int(scene.holding is not None),'predicted_xy':[round(v,5) for v in q],
                    'predicted_holding':scene.holding is not None,
                    'mode':'transport' if scene.holding is not None else 'approach'})
            chunks.append({'id':len(chunks),'start_step':t,'observed_object_xy':list(scene.blocks[src]),
              'predicted_waypoint':list(map(float,selected)),'predicted_confidence':conf,
              'predictions':active})
        k=t-start
        command=active[k]['command']
        before=list(scene.eef)
        pre_holding=scene.holding
        pre_objects={c:list(v) for c,v in scene.blocks.items()}
        pre_zones={c:list(v) for c,v in scene.zones.items()}
        lag=.37 if case=='lag' and t>=13 else 1.
        # Apply the recorded relative action rather than regenerating control,
        # to expose stale action-chunk errors after perturbations.
        move=[float(v*lag) for v in command]
        scene.eef=[float(np.clip(before[j]+move[j],.04,.96)) for j in (0,1)]
        event=None
        if scene.holding is None:
            if math.dist(scene.eef,scene.blocks[src])<.077:
                scene.holding=src;event='grasp'
        else:
            scene.blocks[src]=list(scene.eef)
            if math.dist(scene.eef,scene.zones[dst]) < .075:
                scene.holding=None;scene.released=True;scene.terminated=True;event='delivered'
        if event:events.append({'step':t,'type':'success','message':event})
        obj=list(pre_objects[src]);goal=list(pre_zones[dst]);
        # The policy waypoint is not the observed object position. Keep a separate
        # target selection error signal to avoid conflating grounding with perception.
        perceived=list(obj)
        # Compare against the target appropriate for the *current action chunk*;
        # don't mistake a grasp-state transition for a perceptual error.
        selected_truth=goal if active[k]['mode']=='transport' else obj
        observation={'language_instruction':instruction(src,dst),
          'object_xy':list(map(float,perceived)),'camera_resolution':[len(im[0]),len(im)],
          'policy_waypoint':list(map(float,last_prediction))}
        if save_camera:
            out=io.BytesIO();Image.fromarray(im).resize((160,160),resample=Image.Resampling.NEAREST).save(out,format='PNG',optimize=True)
            observation['camera_png']='data:image/png;base64,'+base64.b64encode(out.getvalue()).decode('ascii')
        f={'step':t,'timestamp':round(t/FPS,4),
          'state':{'eef_xy':before,'gripper_closed':int(pre_holding is not None),
                   'holding':pre_holding is not None},
          'next_state':{'eef_xy':list(scene.eef),'holding':scene.holding is not None},
          'observation':observation,
          'world':{'object_xy':obj,'target_xy':goal,
                   'objects':pre_objects,
                   'zones':pre_zones},
          'action':{'predicted':command,'executed':move,
                    'gripper_command':int(scene.holding is not None),
                    'chunk_id':len(chunks)-1,'chunk_offset':k,
                    'expected_eef_xy':active[k]['predicted_xy'],
                    'predicted_holding':scene.holding is not None,
                    'mode':active[k]['mode']},
          'signals':{'translation_error':round(math.dist(command,move),6),
                     'object_observation_error':0.0,
                     'waypoint_grounding_error':round(math.dist(last_prediction,selected_truth),6),
                     'grasp_state_mismatch':0,'distance_to_target':math.dist(scene.eef,goal)}}
        frames.append(f)
        if k==len(active)-1:active=[]
        if scene.terminated:break
    success=scene.success(src,dst)
    return {'schema_version':'0.2-trained-policy','id':f'vla_{src}_{dst}_{case}_{seed}',
        'title':f'Learned policy · {src}→{dst} · {case}',
        'source':'learned_rgb_language_policy_2d_sim','synthetic':True,
        'policy':'TinyVLAPolicy: trainable RGB visual encoder + instruction embedding; waypoint output + scripted servo/grasp',
        'task':instruction(src,dst),'outcome':'success' if success else 'failure',
        'injected_fault':case,'fps':FPS,'chunk_horizon':chunk_horizon,'dimensions':['x','y'],
        'action_units':'normalized XY displacement per step',
        'summary':{'steps':len(frames),'duration_sec':round(len(frames)/FPS,3),
                   'chunks':len(chunks),
                   'mean_action_gap':round(float(np.mean([x['signals']['translation_error'] for x in frames])),5),
                   'max_observation_gap':0.0,
                   'mean_waypoint_error':round(float(np.mean([x['signals']['waypoint_grounding_error'] for x in frames])),5)},
        'frames':frames,'chunks':chunks,'events':events,
        'model_kind':'supervised RGB+language visual waypoint model, NOT a pretrained foundation VLA',
        'model_trained':True}

def batch_eval(model,seeds=range(40), cases=('nominal','shift','stale_camera','language_ablation','camera_blackout','lag'), episodes_dir=None,save_camera=False):
    summary=[];episodes=[]
    for case in cases:
        for j,seed in enumerate(seeds):
            src=['red','blue'][seed%2];dst=['green','yellow'][(seed//2)%2]
            horizon=12 if case=='long_chunk' else 4
            ep=run_episode(model,seed,src,dst,case,horizon,save_camera=save_camera)
            episodes.append(ep)
            summary.append({'case':case,'seed':seed,'task':f'{src}->{dst}',
                            'success':ep['outcome']=='success','steps':ep['summary']['steps']})
            if episodes_dir:
                dest=pathlib.Path(episodes_dir);dest.mkdir(parents=True,exist_ok=True)
                (dest/f'{ep["id"]}.json').write_text(json.dumps(ep))
    return summary,episodes

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',default='models/tiny_vla.pt');p.add_argument('--seeds',type=int,default=24);p.add_argument('--out',default='experiments/eval.json');p.add_argument('--save-episodes',action='store_true');a=p.parse_args()
    model=load(a.model);res,_=batch_eval(model,range(a.seeds),episodes_dir='data/vla_eval' if a.save_episodes else None)
    pathlib.Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(res,indent=2))
    for case in sorted({x['case'] for x in res}):
        arr=[x for x in res if x['case']==case]; print(case,sum(x['success'] for x in arr),'/',len(arr))
