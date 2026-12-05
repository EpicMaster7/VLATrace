"""Convert independently recorded LIBERO episodes to portable RolloutLab JSON.

Use in the same Colab environment after colab_record_more.py.
Reads the actual recorded Parquet + both videos, does not invent predicted
future action chunks, actuator faults, or unobserved outcomes.
"""
from __future__ import annotations
import base64
import io
import json
from pathlib import Path
import zipfile

import av
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path('/content/rolloutlab_followup')
OUT = ROOT / 'portable_traces'
OUT.mkdir(parents=True,exist_ok=True)

def read_images(path: Path, *, image_side=240, quality=69):
    imgs=[]
    with av.open(str(path)) as av_file:
        for frame in av_file.decode(video=0):
            im=frame.to_image().convert('RGB')
            im.thumbnail((image_side,image_side))
            buff=io.BytesIO()
            im.save(buff,'JPEG',quality=quality)
            imgs.append('data:image/jpeg;base64,'+base64.b64encode(buff.getvalue()).decode('ascii'))
    return imgs

def convert_run(run_dir: Path):
    evalpath=run_dir/'eval_info.json'
    if not evalpath.exists():return None
    evalinfo=json.loads(evalpath.read_text())
    taskrow=evalinfo['per_task'][0]
    taskid=int(taskrow['task_id']); suite=taskrow['task_group']
    epinfo=taskrow['metrics']['per_episode'][0]
    rec=run_dir/'recordings'/f'{suite}_{taskid}'
    info=json.loads((rec/'meta/info.json').read_text())
    parq=rec/'data/chunk-000/file-000.parquet'
    df=pd.read_parquet(parq)
    n=len(df)
    cams=['observation.images.image','observation.images.image2']
    pictures={k:read_images(rec/'videos'/k/'chunk-000/file-000.mp4') for k in cams}
    for k,v in pictures.items():
        if len(v)!=n: raise RuntimeError(f'Video frame count {len(v)} != parquet rows {n}, {k}')
    descriptions=json.loads((run_dir/'task_descriptions.json').read_text())
    task=str(descriptions.get(f'{suite}_{taskid}', ''))
    frames=[]
    for i,row in df.iterrows():
        s=np.asarray(row['observation.state'],dtype=float).ravel()
        a=np.asarray(row['action'],dtype=float).ravel()
        if len(s)!=8 or len(a)!=7 or not np.isfinite(s).all() or not np.isfinite(a).all():
            raise ValueError(f'Invalid vector shape or value at row {i}')
        frames.append(dict(step=int(i),source_frame_index=int(row['frame_index']),
                           timestamp=float(row['timestamp']),state=s.tolist(),action=a.tolist(),
                           images={k:pictures[k][i] for k in cams},
                           reward=float(np.asarray(row['next.reward']).ravel()[0]),
                           success=bool(np.asarray(row['next.success']).ravel()[0]),
                           done=bool(np.asarray(row['next.done']).ravel()[0])))
    result={
        'format':'rolloutlab-lerobot-recording-v1',
        'provenance':{'kind':'lerobot-dataset-recording','dataset_repo_id':f'local:{suite}_{taskid}',
                      'episode_index':0,'model_checkpoint':'HuggingFaceVLA/smolvla_libero',
                      'environment':f'LIBERO Object / task {taskid} / seed {epinfo["seed"]}',
                      'exporter':'RolloutLab recorded-episode converter',
                      'source':str(run_dir),'synthetic':False},
        'task':task,'outcome':'success' if epinfo['success'] else 'failure',
        'fps':float(info['fps']),'state_dimensions':8,'action_dimensions':7,'cameras':cams,
        'state_units':'dataset-native (unmodified)','action_units':'dataset-native (unmodified)',
        'what_is_recorded':'two RGB cameras, state, selected 7D action, outcome, reward, timestamps',
        'what_is_not_recorded':'unexecuted predicted future action chunks; measured actuator error; causal fault labels',
        'frames':frames,
    }
    outfile=OUT/f'{suite}_task{taskid}_seed{epinfo["seed"]}.json'
    outfile.write_text(json.dumps(result,separators=(',',':')))
    print('Converted',outfile.name,n,'frames','success=',epinfo['success'],flush=True)
    return outfile

def main():
    converted=[]
    for d in sorted(ROOT.glob('libero_object_task*_seed*')):
        try:
            v=convert_run(d)
            if v:converted.append(v)
        except Exception as e:
            print(f'Cannot convert {d.name}: {e}',flush=True)
    if not converted:
        raise RuntimeError('No complete recordings found. Run colab_record_more.py first.')
    archive=Path('/content/rolloutlab_portable_traces.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in converted:z.write(p,p.name)
    print('Portable JSON archive:',archive,round(archive.stat().st_size/1e6,2),'MB')
    return archive

if __name__=='__main__':main()
