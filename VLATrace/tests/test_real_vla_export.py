import numpy as np
import pytest
from real_vla.export import export_dataset, _image_url, FORMAT

class FakeMeta:
    fps=20

class FakeDataset:
    meta=FakeMeta()
    def __init__(self):
        self.samples=[]
        for episode in (0,1):
            for i in range(5):
                self.samples.append({'episode_index':episode,'frame_index':i,
                                     'timestamp':i/20.,
                                     'observation.state':np.array([i,1,2,3,4,5,6,7]),
                                     'action':np.array([0.1,-.1,.0,.0,.0,.0,1.]),
                                     'observation.images.image':np.zeros((3,32,32),dtype=np.float32),
                                     'observation.images.image2':np.ones((32,32,3),dtype=np.uint8)*255})
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):return self.samples[i]

def test_episode_filter_7d_8d_and_two_cameras():
    e=export_dataset(FakeDataset(),repo_id='a/b',episode_id=1,outcome='unknown',policy='my/policy')
    assert e['format']==FORMAT
    assert len(e['frames'])==5
    assert len(e['frames'][0]['state'])==8 and len(e['frames'][0]['action'])==7
    assert len(e['cameras'])==2
    assert e['frames'][0]['images']['observation.images.image'].startswith('data:image/jpeg;base64,')
    assert e['outcome']=='unknown'
    assert 'chunks' not in e
    assert e['provenance']['model_checkpoint']=='my/policy'

def test_subsampling():
    e=export_dataset(FakeDataset(),repo_id='a/b',episode_id=0,stride=2,max_frames=3)
    assert len(e['frames'])==3
    assert [x['source_frame_index'] for x in e['frames']]==[0,2,4]

def test_missing_mandatory_vector_rejected():
    d=FakeDataset(); del d.samples[0]['action']
    with pytest.raises(KeyError,match='action'):
        export_dataset(d,repo_id='a/b',episode_id=0)

def test_outcome_never_guessed():
    d=FakeDataset()
    with pytest.raises(ValueError,match='outcome'):
        export_dataset(d,repo_id='a/b',episode_id=0,outcome='maybe')

def test_image_protects_bad_shape():
    with pytest.raises(ValueError):_image_url(np.ones((3,3)))
