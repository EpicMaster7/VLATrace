"""FastAPI server for the offline browser debugger."""
from __future__ import annotations
import json, re
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .analysis import dtw_align,diagnostics
from .schema import validate_episode
from .simulator import generate_all

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
STATIC=ROOT/'static'
app=FastAPI(title='Rollout Lab',description='Synthetic VLA-shaped debugging prototype',version='0.1')
app.mount('/static',StaticFiles(directory=STATIC),name='static')

def ensure_samples():
    if not (DATA/'clean.json').exists(): generate_all(DATA)

def load_episode(eid):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',eid): raise HTTPException(400,'Invalid episode ID')
    ensure_samples()
    path=DATA/f'{eid}.json'
    if not path.exists(): raise HTTPException(404,'Episode not found')
    ep=json.loads(path.read_text())
    try: validate_episode(ep)
    except ValueError as exc: raise HTTPException(500,str(exc))
    return ep

@app.get('/')
def index(): return FileResponse(STATIC/'index.html')

@app.get('/api/health')
def health(): return {'status':'ok','mode':'offline synthetic demonstration'}

@app.get('/api/episodes')
def list_episodes():
    ensure_samples()
    summaries=[]
    for path in sorted(DATA.glob('*.json')):
        try: ep=load_episode(path.stem)
        except HTTPException: continue
        summaries.append({k:ep.get(k) for k in ('id','title','task','outcome','source','synthetic','policy','injected_fault','summary')})
    return summaries

@app.get('/api/episodes/{eid}')
def get_episode(eid:str):
    ep=load_episode(eid)
    return {**ep,'diagnostics':diagnostics(ep)}

@app.get('/api/compare/{reference_id}/{query_id}')
def compare(reference_id:str,query_id:str):
    return dtw_align(load_episode(reference_id),load_episode(query_id))

class EpisodePayload(BaseModel):
    data:dict

@app.post('/api/episodes/import')
def import_episode(payload:EpisodePayload):
    ep=payload.data
    try: validate_episode(ep)
    except ValueError as exc: raise HTTPException(422,str(exc))
    # Preserve clear attribution when importing custom synthetic / real sources.
    ident='import_'+re.sub(r'[^A-Za-z0-9_-]','_',ep['id'])[:60]
    ep['id']=ident
    blob=json.dumps(ep)
    if len(blob)>8_000_000: raise HTTPException(413,'Episode exceeds 8MB limit')
    DATA.mkdir(exist_ok=True)
    (DATA/f'{ident}.json').write_text(blob)
    return {'id':ident,'message':'Episode imported'}
