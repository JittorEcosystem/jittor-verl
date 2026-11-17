"""HOST source/registry/scalar-placement contracts; no real framework imports."""
import ast
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest


class TestEagerMaskDevice(unittest.TestCase):
    def setUp(self):
        self.modules = dict(sys.modules); self.paths = list(sys.path); self.env = dict(os.environ)
        self.temp = tempfile.TemporaryDirectory(prefix='HOST-eager-mask-'); self.root = Path(self.temp.name)
        here = Path(__file__).resolve().parent
        self.product = here.parent/'jittor_verl'
        package = types.ModuleType('jittor_verl'); package.__path__ = []; sys.modules['jittor_verl'] = package
        common = self.load('jittor_verl._common', self.product/'_common.py')
        dummy = types.ModuleType('jittor_verl.jagged_positions');sys.modules[dummy.__name__] = dummy
        dummy._position_is_dense = dummy._position_requires_grad = dummy._ragged_dimension = lambda *args: None
        self.load('jittor_verl.jagged_loss_mask', self.product/'jagged_loss_mask.py')
        self.adapter = self.load('jittor_verl.eager_mask_device', self.product/'eager_mask_device.py')
        paths = self.load('_eager_paths', here/'_paths.py')
        public = types.ModuleType('_HOST_eager_public'); public.__path__ = [str(paths.compat_source())]
        sys.modules[public.__name__] = public
        self.patcher = importlib.import_module(public.__name__+'.module_patcher'); self.handles=[]
        def replace(owner,name,new,expected): self.handles.append(self.patcher.patch_method(owner,name,new,expected=expected))
        common.replace = self.adapter.replace = replace
        common.replace_bound_aliases = self.adapter.replace_bound_aliases = lambda prefix,name,old,new: [replace(module,name,new,old)for path,module in tuple(sys.modules.items())if module is not None and(path==prefix or path.startswith(prefix+'.'))and vars(module).get(name)is old]
        root = types.ModuleType('transformers');root.__version__='5.9.0';root.__path__=[];sys.modules['transformers']=root
        filename = self.root/'masking_utils.py';shutil.copyfile(here/'fixtures/transformers_masking_utils.original.txt',filename)
        module = types.ModuleType(self.adapter.MODULE);module.__file__=str(filename);sys.modules[module.__name__]=module
        self.calls=[];self.mask=types.SimpleNamespace(device='cuda:1');self.minimum=-65504.0
        torch=types.SimpleNamespace(float32=object())
        torch.finfo=lambda dtype:types.SimpleNamespace(min=self.minimum)
        def tensor(value,**kwargs):
            result=types.SimpleNamespace(value=value,**kwargs);self.calls.append(('tensor',result));return result
        def where(mask,zero,other):
            self.calls.append(('where',mask,zero,other))
            if isinstance(other,float): raise RuntimeError('HOST raw scalar boundary')
            return types.SimpleNamespace(device=mask.device,dtype=zero.dtype,other=other)
        torch.tensor=tensor;torch.where=where
        module.torch=torch;module.causal_mask_function=lambda *args:None
        def sdpa(**kwargs): self.calls.append(('sdpa',kwargs));return self.mask
        module.sdpa_mask=sdpa
        defaults=(0,0,module.causal_mask_function,None,torch.float32,False,False,'cpu')
        code=self.adapter._original_code(filename.read_bytes(),str(filename))
        module.eager_mask=types.FunctionType(code,vars(module),'eager_mask',defaults)
        class Registry:
            def __init__(self):self._local_mapping={}
            def __getitem__(self,key):return self._local_mapping.get(key,self._global_mapping[key])
        Registry.__name__=Registry.__qualname__='AttentionMaskInterface';Registry.__module__=module.__name__
        self.other=object();Registry._global_mapping={'eager':module.eager_mask,'sdpa':self.other}
        module.AttentionMaskInterface=Registry;module.ALL_MASK_ATTENTION_FUNCTIONS=Registry()
        self.module=module;self.original=module.eager_mask
        alias=types.ModuleType('transformers._HOST_eager_alias');alias.eager_mask=self.original;sys.modules[alias.__name__]=alias;self.alias=alias
        os.environ[self.adapter.FLAG]='1'

    @staticmethod
    def load(name,path):
        spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module

    def tearDown(self):
        for handle in reversed(self.handles):self.patcher.restore_method(handle)
        for name in tuple(sys.modules):
            if name not in self.modules:del sys.modules[name]
        sys.modules.update(self.modules);sys.path[:]=self.paths;os.environ.clear();os.environ.update(self.env);self.temp.cleanup()

    def test_original_scalar_boundary_and_registry_after(self):
        with self.assertRaisesRegex(RuntimeError,'raw scalar'):self.original(2,3,5,device='cuda:1')
        where=self.module.torch.where;self.calls.clear();self.assertTrue(self.adapter.patch_masking(self.module))
        actual=self.module.ALL_MASK_ATTENTION_FUNCTIONS['eager']
        self.assertIs(actual,self.module.eager_mask);self.assertIs(actual,self.alias.eager_mask);self.assertIs(actual.__wrapped__,self.original)
        result=actual(2,3,5,device='cuda:1');self.assertEqual(result.device,'cuda:1');self.assertIs(self.module.torch.where,where)
        self.assertEqual([x[0]for x in self.calls],['sdpa','tensor','tensor','where'])
        other=self.calls[-1][-1];self.assertEqual(other.value,self.minimum);self.assertEqual(other.device,self.mask.device);self.assertIs(other.dtype,self.module.torch.float32)
        self.assertIs(self.module.AttentionMaskInterface._global_mapping['sdpa'],self.other)

    def test_cpu_and_dtype_pass_through(self):
        self.mask.device='cpu';dtype=object();self.adapter.patch_masking(self.module)
        result=self.module.eager_mask(1,2,2,dtype=dtype,device='cpu');self.assertEqual(result.device,'cpu');self.assertIs(result.dtype,dtype)

    def test_skip_none_preserves_no_materialization(self):
        self.module.sdpa_mask=lambda **kwargs:None;self.adapter.patch_masking(self.module)
        self.assertIsNone(self.module.eager_mask(1,2,2));self.assertEqual(self.calls,[])

    def test_owned_idempotence_unknown_registry_and_defaults_refused(self):
        self.adapter.patch_masking(self.module);self.assertFalse(self.adapter.patch_masking(self.module))
        self.module.AttentionMaskInterface._global_mapping['eager']=lambda:None
        with self.assertRaises(self.adapter.UnsupportedAdapterVersion):self.adapter.patch_masking(self.module)

    def test_local_registry_owner_refused_before_changes(self):
        self.module.ALL_MASK_ATTENTION_FUNCTIONS._local_mapping['eager']=self.original
        with self.assertRaises(self.adapter.UnsupportedAdapterVersion):self.adapter.patch_masking(self.module)
        self.assertEqual(self.handles,[])

    def test_original_unknown_owner_defaults_and_code_refused(self):
        self.original.__defaults__=self.original.__defaults__[:-1]+('cuda:1',)
        with self.assertRaises(self.adapter.UnsupportedAdapterVersion):self.adapter.patch_masking(self.module)
        self.assertEqual(self.handles,[])

    def test_source_and_version_refused(self):
        sys.modules['transformers'].__version__='5.9.1'
        with self.assertRaises(self.adapter.UnsupportedAdapterVersion):self.adapter.patch_masking(self.module)
        sys.modules['transformers'].__version__='5.9.0';Path(self.module.__file__).write_text('# changed\n'+Path(self.module.__file__).read_text())
        with self.assertRaises(self.adapter.UnsupportedAdapterVersion):self.adapter.patch_masking(self.module)
        self.assertEqual(self.handles,[])

    def test_disabled_and_public_registration(self):
        os.environ[self.adapter.FLAG]='0';self.assertFalse(self.adapter.patch_masking(self.module));calls=[];self.adapter.register(lambda *args:calls.append(args));self.assertEqual(calls,[])
        os.environ[self.adapter.FLAG]='1';self.adapter.register(lambda *args:calls.append(args));self.assertEqual(calls,[(self.adapter.MODULE,self.adapter.patch_masking)])
        os.environ[self.adapter.FLAG]='invalid'
        with self.assertRaises(self.adapter.UnsupportedAdapterVersion):self.adapter.register(lambda *args:None)

    def test_scalar_guard_and_transaction_restore(self):
        with self.assertRaises(ValueError):self.adapter._materialize_mask_scalar(-1.0,self.mask,self.module.torch.float32,self.module.torch)
        mapping=self.module.AttentionMaskInterface._global_mapping;self.adapter.patch_masking(self.module)
        for handle in reversed(self.handles):self.patcher.restore_method(handle)
        self.handles=[];self.assertIs(self.module.eager_mask,self.original);self.assertIs(self.alias.eager_mask,self.original);self.assertIs(self.module.AttentionMaskInterface._global_mapping,mapping)

    def test_exact_single_expression_replacement(self):
        original=self.original;replacement=self.adapter._prepare(original,Path(self.module.__file__).read_bytes(),self.module.__file__)
        self.assertIs(replacement.__globals__,vars(self.module));self.assertIs(replacement.__defaults__,original.__defaults__)
        self.assertEqual(tuple(c.cell_contents for c in replacement.__closure__),(self.adapter._materialize_mask_scalar,))
        source=Path(self.module.__file__).read_text();tree=ast.parse(source);function=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='eager_mask')
        expected=ast.dump(ast.parse(self.adapter._EXPRESSION,mode='eval').body);self.assertEqual(sum(isinstance(x,ast.Call)and ast.dump(x)==expected for x in ast.walk(function)),1)

if __name__=='__main__':unittest.main()
