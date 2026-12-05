"""Build a labeled test fixture for the standalone viewer; NOT real VLA data."""
import io,base64,json
from PIL import Image,ImageDraw

def image(pos, wrist=False):
    im=Image.new('RGB',(160,120),'#0c1e2e');d=ImageDraw.Draw(im)
    d.rectangle((25,23,135,100),outline='#547597',width=2)
    px=int(30+pos*93);py=60
    d.ellipse((px-9,py-9,px+9,py+9),fill='#f16c64')
    if wrist:
        d.rectangle((px-10,82,px+10,94),fill='#a9e7ff')
    else:
        d.rectangle((115,37,139,60),fill='#d1cf9c')
    b=io.BytesIO();im.save(b,'JPEG');return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode('ascii')
frames=[]
for i in range(25):
    pos=i/24
    frames.append({'step':i,'source_frame_index':i,'timestamp':i/20,'state':[pos,0.5,0,0,0,0,0,0],
                   'action':[.04 if i<24 else 0,0,0,0,0,0,1 if i>19 else -1],
                   'images':{'observation.images.image':image(pos), 'observation.images.image2':image(pos,True)}})
obj={'format':'rolloutlab-lerobot-recording-v1',
'provenance':{'kind':'explicit-test-fixture','dataset_repo_id':'test-fixture-only','episode_index':0,'model_checkpoint':'none — generated fixture','synthetic':True},
'task':'Move red block to yellow target (fixture only)','outcome':'unknown','fps':20,
'state_units':'illustrative','action_units':'illustrative','state_dimensions':8,'action_dimensions':7,
'cameras':['observation.images.image','observation.images.image2'],'frames':frames}
open('real_vla/fixture.json','w').write(json.dumps(obj))
html=open('real_vla/viewer.html').read();html=html.replace('__FIXTURE_HERE__',json.dumps(obj,separators=(',',':')))
open('real_vla/RolloutLab_Real_VLA_Inspector.html','w').write(html)
print('Wrote standalone inspector',len(html),'bytes')
