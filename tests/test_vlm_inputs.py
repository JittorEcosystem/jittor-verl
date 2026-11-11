"""Host routing and fail-closed contracts; actual CUDA is separately selected."""
import ast
import hashlib
from pathlib import Path
import types
import pytest

SOURCE = Path(__file__).parents[1] / 'jittor_verl/vlm_inputs.py'

def load_contract():
    names = {'_move', '_relocate', 'patch_transformer_engine', 'register'}
    body = []
    for node in ast.parse(SOURCE.read_text()).body:
        if isinstance(node, ast.Assign):
            body.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            body.append(node)
    ns = {'os': types.SimpleNamespace(environ={}), 'UnsupportedAdapterVersion': RuntimeError,
          'Path': Path, 'hashlib': hashlib, 'inspect': types.SimpleNamespace(getsourcefile=lambda m: __file__)}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), 'exec'), ns)
    return ns

class Device:
    def __init__(self, kind): self.type = kind
    def __eq__(self, other): return isinstance(other, Device) and self.type == other.type
class Leaf:
    def __init__(self, device, dtype='fp32', data=None):
        self.device, self.dtype, self.data, self.moves = device, dtype, data, 0
    def to(self, *, device):
        self.moves += 1
        return Leaf(device, self.dtype, self.data)

def test_visual_dtype_values_and_other_leaves_preserved():
    ns = load_contract(); cpu, cuda = Device('cpu'), Device('cuda'); token, pixels, grid = Leaf(cuda,'int64'), Leaf(cpu), Leaf(cpu,'int64'); opaque = object()
    original = {'input_ids': token, 'pixel_values': pixels, 'image_grid_thw': grid, 'opaque': opaque}
    result = ns['_relocate'](original, Leaf)
    assert result['input_ids'] is token and result['opaque'] is opaque
    assert result['pixel_values'].device is cuda and result['pixel_values'].dtype == pixels.dtype
    assert result['image_grid_thw'].dtype == grid.dtype and pixels.device is cpu
    assert pixels.moves == grid.moves == 1

def test_text_and_cpu_paths_keep_original_object():
    ns = load_contract(); plain = {'input_ids': Leaf(Device('cuda'))}; assert ns['_relocate'](plain,Leaf) is plain
    host = {'input_ids':Leaf(Device('cpu')),'pixel_values':Leaf(Device('cpu'))}; assert ns['_relocate'](host,Leaf) is host

def test_container_structure_and_opaque_identity_preserved():
    ns = load_contract(); marker = object(); leaf=Leaf(Device('cpu'),'int64'); source={'a':[(leaf,marker),None]}; result=ns['_move'](source,Device('cuda'),Leaf)
    assert isinstance(result,dict) and isinstance(result['a'],list) and isinstance(result['a'][0],tuple)
    assert result['a'][0][1] is marker and result['a'][1] is None

def test_missing_actual_target_tensor_rejected():
    with pytest.raises(RuntimeError): load_contract()['_relocate']({'pixel_values':Leaf(Device('cpu'))},Leaf)

def test_optin_gate_and_invalid_configuration():
    ns=load_contract(); assert ns['patch_transformer_engine'](None) is False
    ns['os'].environ[ns['FLAG']]='invalid'
    with pytest.raises(ValueError): ns['patch_transformer_engine'](None)

def test_source_change_rejected_before_framework_import():
    ns=load_contract(); ns['os'].environ[ns['FLAG']]='1'; ns['require_version']=lambda *a:None
    with pytest.raises(RuntimeError,match='source changed'): ns['patch_transformer_engine'](types.SimpleNamespace())

def test_only_exact_engine_callback_registered():
    ns=load_contract(); called=[]; ns['register'](lambda *args:called.append(args)); assert called == []
    ns['os'].environ[ns['FLAG']]='1'; ns['register'](lambda *args:called.append(args))
    assert called == [('verl.workers.engine.fsdp.transformer_impl',ns['patch_transformer_engine'])]
