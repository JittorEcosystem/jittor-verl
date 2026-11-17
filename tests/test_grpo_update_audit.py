"""Host-only evidence validation; no model or optimizer computation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

def load():
    spec = importlib.util.spec_from_file_location('grpo_update_audit', ROOT/'tools/reproduction/grpo_update_audit.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def digest(value, dtype='torch.float16'):
    a = np.asarray(value, dtype=np.float16)
    return load().parameter_digest([SimpleNamespace(shape=a.shape, dtype=dtype)], [a])

def rows():
    out=[]
    for rank in (0, 1):
        for i in range(1, 4):
            out.append(dict(rank=rank, pid=100+rank, optimizer_call=i, step=i,
                effective_update=True, nonzero_gradients=1, parameters=1,
                parameters_before=digest([i, -i]), parameters_after=digest([i+1, -i-1]),
                parameter_chain_continuous=True))
    return out

def test_order_shape_dtype_and_original_bytes_are_hashed():
    assert digest([1,2])['sha256'] != digest([2,1])['sha256']
    assert digest([1,2])['sha256'] != digest([1,2], 'torch.float32')['sha256']
    assert digest([1,2])['sha256'] != digest([[1,2]])['sha256']
    assert digest([0.0])['sha256'] != digest([-0.0])['sha256']
    api=load();a=np.array([1],dtype=np.float16);p=SimpleNamespace(shape=(1,),dtype='torch.float16')
    assert api.parameter_digest([p,p],[a,a*2])['sha256'] != api.parameter_digest([p,p],[a*2,a])['sha256']

def test_continuous_three_updates_on_both_ranks():
    assert load().update_chain(rows())['passed']

@pytest.mark.parametrize('kind', ['zero-gradient','no-update','discontinuity','duplicate-call','missing-rank','wrong-pid','invalid-digest','observer-chain'])
def test_invalid_update_evidence_fails(kind):
    records=rows()
    if kind=='zero-gradient': records[1]['nonzero_gradients']=0
    elif kind=='no-update': records[1]['parameters_after']=records[1]['parameters_before']
    elif kind=='discontinuity': records[1]['parameters_before']=digest([9,8])
    elif kind=='duplicate-call': records[1]['optimizer_call']=1
    elif kind=='missing-rank': records=records[:3]
    elif kind=='wrong-pid': records[1]['pid']=999
    elif kind=='invalid-digest': records[1]['parameters_before']['sha256']='x'*64
    else: records[1]['parameter_chain_continuous']=False
    assert not load().update_chain(records)['passed']


@pytest.mark.parametrize('shape,local_shape', [((8,4),(4,4)), ((8,4),(0,4))])
def test_global_shape_and_local_shard_shape_are_independent(shape, local_shape):
    local=SimpleNamespace(shape=local_shape)
    parameter=SimpleNamespace(shape=shape, dtype='torch.float16', to_local=lambda:local)
    value=np.zeros(local_shape,dtype=np.float16)
    result=load().parameter_digest([parameter],[value])
    assert result['parameters'][0]['global_shape']==list(shape)
    assert result['parameters'][0]['local_shape']==list(local_shape)
    wrong=np.zeros((1,4),dtype=np.float16)
    with pytest.raises(ValueError,match='snapshot shape'):
        load().parameter_digest([parameter],[wrong])
