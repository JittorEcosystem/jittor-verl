"""Offline envelope/lifecycle contracts only; no device or full-library claim."""
import copy,json,sys,types
import pytest
from jittor_verl import amp_checkpoint as api
STATE={'scale':2.0,'growth_factor':2.0,'backoff_factor':0.5,'growth_interval':2,'_growth_tracker':1}
class Scaler:
 def __init__(self,state=None,enabled=True):self.state=copy.deepcopy(STATE if state is None else state);self.enabled=enabled;self.loads=0
 def state_dict(self):return copy.deepcopy(self.state)
 def load_state_dict(self,value):self.loads+=1;self.state=copy.deepcopy(value)
 def is_enabled(self):return self.enabled
@pytest.fixture
def engine(monkeypatch):
 dist=types.SimpleNamespace(is_initialized=lambda:True,get_rank=lambda:0,get_world_size=lambda:1,all_gather_object=lambda rows,value:rows.__setitem__(0,value))
 monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(distributed=dist,__version__='fixture-api'))
 return types.SimpleNamespace(scaler=Scaler(),_autocast_dtype='fixture-fp16')
def path(engine,tmp):return api._path(tmp,api._identity(engine))
def test_state_roundtrip_uses_exact_public_data(engine,tmp_path):
 api.save_state(engine,tmp_path);expected=api.read_state(engine,tmp_path);engine.scaler.state['scale']=128.0;api.restore_state(engine,expected);assert engine.scaler.state==STATE and engine.scaler.loads==1
@pytest.mark.parametrize('kind',['disabled','absent'])
def test_no_enabled_scaler(engine,tmp_path,kind):
 engine.scaler=Scaler({},False)if kind=='disabled'else None;api.save_state(engine,tmp_path);state=api.read_state(engine,tmp_path);api.restore_state(engine,state);assert state==({}if kind=='disabled'else None)
@pytest.mark.parametrize('field,value',[('rank',False),('rank',1),('world_size',2),('autocast_dtype','other'),('scaler_type','other'),('torch_api_version','other'),('engine_source_sha256','other'),('schema',api.SCHEMA+1)])
def test_wrong_identity_rejected(engine,tmp_path,field,value):
 api.save_state(engine,tmp_path);p=path(engine,tmp_path);data=json.loads(p.read_text());data[field]=value;p.write_text(json.dumps(data))
 with pytest.raises(ValueError,match='admission failed'):api.read_state(engine,tmp_path)
@pytest.mark.parametrize('field,value',[('_growth_tracker',-1),('_growth_tracker',2),('growth_interval',True),('scale',float('nan')),('scale',0.0),('backoff_factor',1.0)])
def test_invalid_public_state_rejected(engine,field,value):
 state=dict(STATE);state[field]=value
 with pytest.raises(ValueError):api.restore_state(engine,state)
 assert engine.scaler.loads==0

def test_missing_state_fails_before_original_load(engine,tmp_path):
 calls=[]
 def original(self,local_path,hdfs_path=None,del_local_after_load=True,**kwargs):calls.append('load')
 wrapped=api._wrap(original,'load_checkpoint')
 with pytest.raises(ValueError,match='admission failed'):wrapped(engine,str(tmp_path))
 assert not calls and engine.scaler.loads==0

def test_original_save_load_each_called_once(engine,tmp_path):
 calls=[]
 def original_save(self,local_path,hdfs_path=None,global_step=0,max_ckpt_to_keep=None,**kwargs):calls.append(('save',global_step));return 'saved'
 def original_load(self,local_path,hdfs_path=None,del_local_after_load=True,**kwargs):calls.append(('load',del_local_after_load));return 'loaded'
 save=api._wrap(original_save,'save_checkpoint');load=api._wrap(original_load,'load_checkpoint')
 assert save(engine,str(tmp_path),global_step=3)=='saved';engine.scaler.state['scale']=128.0
 assert load(engine,str(tmp_path),del_local_after_load=False)=='loaded';assert engine.scaler.state==STATE;assert calls==[('save',3),('load',False)]

def test_remote_path_rejected_before_original(engine,tmp_path):
 calls=[]
 def original(self,local_path,hdfs_path=None,**kwargs):calls.append('save')
 with pytest.raises(NotImplementedError):api._wrap(original,'save_checkpoint')(engine,str(tmp_path),hdfs_path='hdfs://fixture')
 assert not calls

def test_opt_out_does_not_touch_module(monkeypatch):
 monkeypatch.delenv('JITTOR_VERL_AMP_CHECKPOINT',raising=False);assert api.patch_engine(object())is False

def test_source_guard_fails_before_class_mutation(monkeypatch,tmp_path):
 monkeypatch.setenv('JITTOR_VERL_AMP_CHECKPOINT','1');monkeypatch.setitem(sys.modules,'verl',types.SimpleNamespace(__version__='0.9.1'));p=tmp_path/'wrong.py';p.write_text('changed source')
 class Engine:pass
 with pytest.raises(api.UnsupportedAdapterVersion,match='source changed'):api.patch_engine(types.SimpleNamespace(__file__=str(p),FSDPEngine=Engine))
 assert vars(Engine).get('save_checkpoint')is None
