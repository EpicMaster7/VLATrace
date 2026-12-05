import pytest
from scripts.import_real_trace import convert

def example():
 return {'id':'demo','source':'external_sim','instruction':'put block in bin','success':True,
  'target_xy':[.75,.5], 'frames':[{'timestamp':0,'state':[.10,.20,.1,0,0,0,0,0],
  'next_state':[.13,.21,.1,0,0,0,0,0],'action':[.3,.1,0,0,0,0,0],
  'commanded_eef_delta_xy':[.03,.01],'object_xy':[.25,.20]}]}

def test_convert_preserves_full_state_and_valid_xy_projection():
 ep=convert(example());assert ep['frames'][0]['robot']['state_vector'][-1]==0
 assert abs(ep['summary']['mean_action_gap'])<1e-6
 assert ep['schema_version']=='external-xy-projection-v1'

def test_convert_rejects_unconverted_policy_action():
 ex=example();del ex['frames'][0]['commanded_eef_delta_xy']
 with pytest.raises(ValueError,match='commanded_eef_delta_xy'):convert(ex)
