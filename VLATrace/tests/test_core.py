import pytest
from fastapi.testclient import TestClient
from app.simulator import generate_all, make_episode, plan_chunk
from app.analysis import dtw_align, diagnostics
from app.schema import validate_episode
from app.server import app

client=TestClient(app)

def test_sample_outcomes():
    clean=make_episode('clean','Clean')
    shift=make_episode('shift','Shift','object_shift')
    lag=make_episode('lag','Lag','actuator_lag')
    assert clean['outcome']=='success'
    assert shift['outcome']=='failure'
    assert lag['outcome']=='failure'
    assert validate_episode(clean)
    assert len(clean['chunks'])>=3
    assert any(c['predictions'][0]['command'] for c in clean['chunks'])

def test_deterministic():
    assert make_episode('s','x')==make_episode('s','x')

def test_diagnostics_flags():
    shift=make_episode('shift','Shift','object_shift')
    lag=make_episode('lag','Lag','actuator_lag')
    assert any('Observation' in d['title'] for d in diagnostics(shift))
    assert any('Command' in d['title'] for d in diagnostics(lag))

def test_dtw_works_different_lengths():
    clean=make_episode('clean','Clean')
    repeat=make_episode('repeat','Repeat','noise')
    shift=make_episode('shift','Shift','object_shift')
    same=dtw_align(clean,clean)
    assert same['mean_aligned_distance']==0
    result=dtw_align(clean,shift)
    assert len(result['alignment'])==len(shift['frames'])
    assert result['mean_aligned_distance']>same['mean_aligned_distance']
    assert all(0<=x['reference_step']<len(clean['frames']) for x in result['alignment'])

def test_http_endpoints():
    assert client.get('/').status_code==200
    assert client.get('/api/health').json()['status']=='ok'
    episodes=client.get('/api/episodes').json()
    assert len(episodes)>=4
    assert client.get('/api/episodes/shift').json()['outcome']=='failure'
    assert client.get('/api/compare/clean/shift').status_code==200
    assert client.get('/api/episodes/nonexistent').status_code==404
    assert client.get('/api/episodes/..bad').status_code==400

def test_episode_validation():
    ep=make_episode('v','Valid')
    ep['frames'][1]['step']=0
    with pytest.raises(ValueError): validate_episode(ep)


def test_recovery_after_observation_refresh():
    failed = make_episode('shift', 'Stale', 'object_shift', seed=3)
    recovered = make_episode('recovery', 'Recovered', 'object_shift_recovered', seed=3)
    assert failed['outcome'] == 'failure'
    assert recovered['outcome'] == 'success'
    assert any(c['start_step'] == 9 for c in recovered['chunks'])
    assert recovered['summary']['max_observation_gap'] == 0.0
    assert len(recovered['frames']) < len(failed['frames'])
