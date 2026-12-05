from pathlib import Path
from zipfile import ZipFile
import json
import re

root=Path(__file__).resolve().parents[1]
required=[
    'app/simulator.py','app/analysis.py','app/server.py','learned_vla/train.py',
    'real_vla/export.py','comparison/build.py','comparison/compare_template.html',
    'colab/RolloutLab_Collect_More_Episodes.ipynb',
    'demos/real_failure_comparison.html',
    'datasets/original_seed1000.zip','datasets/followup_seeds1001_1003.zip',
    'datasets/portable_followup_traces.zip','datasets/portable_seed1000.json',
]
for rel in required:
    p=root/rel
    assert p.exists() and p.stat().st_size>0,rel
html=(root/'demos/real_failure_comparison.html').read_text()
match=re.search(r'<script id="episodes" type="application/json">(.*?)</script>', html, re.S)
assert match, 'missing embedded episodes'
episodes=json.loads(match.group(1))
assert len(episodes)==4
assert sorted(len(e['frames']) for e in episodes)==[165,175,189,280]
assert sum(e['outcome']=='success' for e in episodes)==3
with ZipFile(root/'datasets/followup_seeds1001_1003.zip') as z:
    for seed in [1001,1002,1003]:
        match=[n for n in z.namelist() if n.endswith('/eval_info.json') and f'seed{seed}/' in n]
        assert len(match)==1,(seed,match)
        j=json.loads(z.read(match[0]))
        episode=j['per_task'][0]['metrics']['per_episode'][0]
        assert bool(episode['success'])==(seed!=1003),seed
print('Validated core modules, four-run viewer, input datasets and evaluation outcomes.')
