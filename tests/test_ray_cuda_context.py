"""HOST UUID mapping contracts; actual Ray/NCCL use the true-CUDA gate."""
import importlib
import pytest

@pytest.mark.parametrize('mask,startup,actor,current,rayid,index,target', [
    ('0,1',['u0','u1'],'1',['u0','u1'],'1',1,'u1'),
    ('4,5',['u4','u5'],'5',['u4','u5'],'5',1,'u5'),
    ('4,5',['u4','u5'],'5',['u4','u5'],'1',1,'u5'),
    ('4,5',['u4','u5'],'0',['u4','u5'],'0',0,'u4'),
    ('1,0',['u1','u0'],'1',['u0','u1'],'0',1,'u1'),
    ('4,5',['u4','u5'],'5',['u5'],'5',0,'u5')])
def test_resolve_actual_UUID_without_assuming_Ray_ID_namespace(mask,startup,actor,current,rayid,index,target):
    module=importlib.import_module('jittor_verl.ray_cuda_context')
    row=module.resolve_visible_uuid(mask,startup,actor,current,rayid)
    assert row['index']==index and row['UUID']==target
    assert row['visible_selector']==mask.split(',')[startup.index(target)]

@pytest.mark.parametrize('mask,startup,actor,current,rayid', [
    (None,[],None,[],'0'), ('0,0',['u0','u1'],'0',['u0','u1'],'0'),
    ('0,1',['u0','u0'],'0',['u0'],'0'), ('0,1',['u0','u1'],'1',['foreign'],'1'),
    ('0,1',['u0','u1'],'1',['u0'],'1'), ('1,2',['u1','u2'],'1,2',['u1','u2'],'1'),
    ('4,5',['u4','u5'],'x',['u4','u5'],'x')])
def test_ambiguous_foreign_or_missing_actual_UUID_rejects(mask,startup,actor,current,rayid):
    module=importlib.import_module('jittor_verl.ray_cuda_context')
    with pytest.raises((ValueError,RuntimeError)):
        module.resolve_visible_uuid(mask,startup,actor,current,rayid)


@pytest.mark.parametrize('mask,startup,current,expected', [
    ('0,1',['u0','u1'],['u0','u1'],'0,1'),
    ('4,5',['u4','u5'],['u4','u5'],'4,5'),
    ('4,5',['u4','u5'],['u5'],'5'),
    ('4,5',['u4','u5'],['u5','u4'],'5,4')])
def test_normalized_mask_describes_actual_driver_order(mask,startup,current,expected):
    module=importlib.import_module('jittor_verl.ray_cuda_context')
    assert module.normalized_visible_mask(mask,startup,current)==expected

@pytest.mark.parametrize('mask,startup,current', [
    ('0,1',['u0','u1'],[]), ('0,1',['u0','u1'],['foreign']),
    ('0,1',['u0','u1'],['u0','u0']), ('0,0',['u0','u1'],['u0']),
    ('0,1',['u0','u0'],['u0'])])
def test_normalized_mask_rejects_ambiguous_or_unallocated_UUID(mask,startup,current):
    module=importlib.import_module('jittor_verl.ray_cuda_context')
    with pytest.raises(ValueError):module.normalized_visible_mask(mask,startup,current)
