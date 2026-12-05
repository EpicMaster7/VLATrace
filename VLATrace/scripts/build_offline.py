"""Generate one-file, no-server shareable demo with precomputed API responses."""
from pathlib import Path
import json, sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.analysis import diagnostics,dtw_align
from app.simulator import generate_all

samples=generate_all(ROOT/'data')
# Trained-policy episodes were generated with `python scripts/generate_learned_episodes.py`.
# Keep existing midpoint cases alongside new learnable-policy experiments.
for path in sorted((ROOT/'data').glob('vla_*.json')):
    samples.append(json.loads(path.read_text()))
all_ep={ep['id']:{**ep,'diagnostics':diagnostics(ep)} for ep in samples}
all_cmp={}
for ref in [e['id'] for e in samples if e['outcome']=='success']:
    for ep in samples:
        if (ref.startswith('vla_')==ep['id'].startswith('vla_')) and (not ref.startswith('vla_') or all_ep[ref]['task']==ep['task']):
            all_cmp[f'{ref}/{ep["id"]}']=dtw_align(all_ep[ref],ep)
summaries=[]
for ep in sorted(samples,key=lambda e:e['id']):
    summaries.append({key:ep.get(key) for key in ('id','title','task','outcome','source','synthetic','policy','injected_fault','summary')})
store={'episodes':all_ep,'summaries':summaries,'comparison':all_cmp}
prelude='''<script>\nwindow.ROLLOUT_OFFLINE=true;\nconst SAMPLE_STORE=__REPLACE__;\nwindow.fetch=async function(url,opts={}){\n const route=String(url);let data;\n if(route==='/api/episodes')data=SAMPLE_STORE.summaries;\n else if(route.startsWith('/api/episodes/'))data=SAMPLE_STORE.episodes[route.split('/').pop()];\n else if(route.startsWith('/api/compare/'))data=SAMPLE_STORE.comparison[route.replace('/api/compare/','')];\n if(!data)return new Response(JSON.stringify({detail:'Offline endpoint not found'}),{status:404,headers:{'Content-Type':'application/json'}});\n return new Response(JSON.stringify(data),{status:200,headers:{'Content-Type':'application/json'}});\n};\n</script>'''.replace('__REPLACE__',json.dumps(store,separators=(',',':')).replace('</','<\\/'))
html=(ROOT/'static/index.html').read_text()
css=(ROOT/'static/styles.css').read_text().split('\n',1)[1] # discard external font import
js=(ROOT/'static/app.js').read_text()
html=html.replace('<link rel="stylesheet" href="/static/styles.css">','<style>'+css+'</style>')
html=html.replace('<script src="/static/app.js"></script>',prelude+'\n<script>'+js+'</script>')
html=html.replace('Local demo','No-install demo')
out=ROOT/'RolloutLab_LearnedVLA_Demo.html'
out.write_text(html)
print('Created',out, 'size',round(out.stat().st_size/1024),'KiB')
