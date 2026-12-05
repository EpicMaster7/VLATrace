"""Regression tests for learned RGB/instruction-conditioned policy extension."""
from pathlib import Path
import json
import math

import numpy as np
from learned_vla.scene import make_scene,target_masks, instruction
from learned_vla.train import load
from learned_vla.rollout import run_episode
from app.schema import validate_episode
from app.analysis import dtw_align

ROOT=Path(__file__).resolve().parents[1]

def get_model():
    return load(ROOT/'models/tiny_vla.pt')

def test_model_uses_language_token_on_same_image():
    model=get_model();scene=make_scene(111);im=scene.camera()
    red,_=model.waypoint(im,'red','green',None)
    blue,_=model.waypoint(im,'blue','green',None)
    assert math.dist(red,blue)>.15
    assert math.dist(red,scene.blocks['red'])<.05
    assert math.dist(blue,scene.blocks['blue'])<.05

def test_model_selects_bin_after_grasp():
    model=get_model();scene=make_scene(115);im=scene.camera()
    left,_=model.waypoint(im,'red','green','red')
    right,_=model.waypoint(im,'red','yellow','red')
    assert math.dist(left,right)>.20
    assert math.dist(left,scene.zones['green'])<.06
    assert math.dist(right,scene.zones['yellow'])<.06

def test_learned_rollout_is_recorded_in_prior_schema():
    model=get_model()
    ep=run_episode(model,0,'red','green','nominal',save_camera=True)
    assert ep['model_trained'] is True
    assert ep['outcome']=='success'
    assert validate_episode(ep)
    assert ep['frames'][0]['observation']['camera_png'].startswith('data:image/png;base64,')
    assert ep['frames'][0]['state']['eef_xy']!=ep['frames'][0]['next_state']['eef_xy']
    assert all('predicted_waypoint' in c for c in ep['chunks'])

def test_stale_camera_experiment_changes_outcome_same_seed():
    model=get_model()
    fresh=run_episode(model,0,'red','green','shift',save_camera=False)
    stale=run_episode(model,0,'red','green','stale_camera',save_camera=False)
    assert fresh['outcome']=='success'
    assert stale['outcome']=='failure'
    assert len(stale['frames'])==62
    aligned=dtw_align(fresh,stale)
    assert aligned['mean_aligned_distance']>0.05

def test_blank_rgb_breaks_grounding():
    model=get_model()
    ep=run_episode(model,0,'red','green','camera_blackout',save_camera=False)
    assert ep['outcome']=='failure'

def test_same_policy_operates_all_four_task_instructions():
    model=get_model()
    for src in ('red','blue'):
        for dst in ('green','yellow'):
            ep=run_episode(model,11,src,dst,'nominal',save_camera=False)
            assert ep['outcome']=='success',(src,dst)
