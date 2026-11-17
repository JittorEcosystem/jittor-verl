"""HOST-only ownership/dispatch contracts; no tensor math or wire execution.

The three complete upstream fixtures retain their original Apache-2.0 notices.
Native/Tensor below are metadata stand-ins, never evidence of CUDA/codec support.
Run only in the authorized server HOST environment, not on a local ML runtime.
"""
import asyncio
import builtins
from importlib import metadata
import importlib.abc
import importlib.util
from operator import itemgetter
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch


class Native:
    def __init__(self, shape=(3,), dtype='float16', device='cuda:1', grad=False,
                 pointer=100, label='row', integers=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.requires_grad, self.pointer, self.label = grad, pointer, label
        self.integers = integers
    def dim(self): return len(self.shape)
    def detach(self): return self
    def cpu(self): return self
    def tolist(self): return list(self.integers)


class Tensor(Native):
    is_nested = False
    def unsqueeze(self, dim):
        if dim != -1: raise AssertionError('HOST only trailing unsqueeze')
        return Tensor(self.shape + (1,), self.dtype, self.device, self.requires_grad,
                      self.pointer, self.label)
    def __getitem__(self, index):
        if isinstance(index, int):
            return Tensor(self.shape[1:], self.dtype, self.device,
                          self.requires_grad, self.pointer, ('row', index))
        return ('original_dense_slice', index)


class Nested:
    is_nested = True
    def __init__(self, rows=None):
        self.rows = list(rows) if rows is not None else [
            Native((3,), pointer=101, label='first'),
            Native((5,), pointer=202, label='second')]
        self.starts = [0]
        for row in self.rows: self.starts.append(self.starts[-1] + row.shape[0])
        self.buffer = Native((self.starts[-1],), self.rows[0].dtype,
                             self.rows[0].device, pointer=303)
        self.offset_buffer = Native((len(self.starts),), 'int64', 'cpu',
                                    pointer=404, integers=self.starts)
        self.length_buffer = None
    @property
    def shape(self): return (len(self.rows), -1)
    @property
    def dtype(self): return self.buffer.dtype
    @property
    def device(self): return self.buffer.device
    def dim(self): return 2
    def values(self): return self.buffer
    def offsets(self): return self.offset_buffer
    def lengths(self): return self.length_buffer
    def unbind(self, dim=0):
        if dim != 0: raise ValueError('sample axis only')
        return tuple(self.rows)


class Batch(dict):
    def __init__(self, *args, batch_size=2, **kwargs):
        super().__init__(*args, **kwargs); self.batch_size = (batch_size,)
    def select(self, *fields):
        return Batch({key: self[key] for key in fields}, batch_size=self.batch_size[0])


class NonTensorData:
    def __init__(self, data): self.data = data


class NonTensorStack:
    def __init__(self, *items): self.items = items
    def tolist(self): return list(self.items)


class TestTransferQueueTensors(unittest.TestCase):
    def setUp(self):
        self.modules = dict(sys.modules); self.environment = dict(os.environ)
        self.meta_path, self.sys_path = list(sys.meta_path), list(sys.path)
        self.tmp = tempfile.TemporaryDirectory(prefix='HOST-tq-tensors-')
        self.root = Path(self.tmp.name); self.handles = []
        here = Path(__file__).resolve().parent
        source = next(p for p in (here.parent/'jittor_verl', here.parent/'product/jittor_verl')
                      if (p/'transfer_queue_tensors.py').is_file())
        self.fixture = here/'fixtures'
        package = types.ModuleType('jittor_verl'); package.__path__ = []
        sys.modules[package.__name__] = package
        common = types.ModuleType('jittor_verl._common')
        class Unsupported(ImportError): pass
        self.Unsupported = common.UnsupportedAdapterVersion = Unsupported
        def require_version(name, versions, source_version=None):
            actual = getattr(sys.modules[name], '__version__', source_version)
            if hasattr(self, 'root_events') and name == 'verl':
                self.root_events.append(('strict_version_gate', actual,
                    getattr(getattr(sys.modules[name], '__spec__', None), '_initializing', None)))
            if actual not in versions or (source_version is not None and source_version not in versions):
                raise Unsupported('unsupported exact version')
        def required(fn): fn._jittor_required_patch = True; return fn
        common.require_version, common.required_patch = require_version, required
        common.replace = self.replace
        def aliases(prefix, name, original, replacement):
            for path, module in tuple(sys.modules.items()):
                if (module is not None and (path == prefix or path.startswith(prefix+'.'))
                        and vars(module).get(name) is original):
                    self.replace(module, name, replacement, original)
        common.replace_bound_aliases = aliases; sys.modules[common.__name__] = common
        positions = types.ModuleType('jittor_verl.jagged_positions')
        positions._position_storage_pointer = lambda value, torch: value.pointer
        positions._position_is_dense = lambda value, torch: isinstance(value, Native)
        positions._position_requires_grad = lambda value, torch: (
            value.values().requires_grad if isinstance(value, Nested) else value.requires_grad)
        positions._ragged_dimension = lambda value, torch: value == -1
        sys.modules[positions.__name__] = positions
        self.load('jittor_verl.jagged_loss_mask', source/'jagged_loss_mask.py')
        self.load('jittor_verl.jagged_engine_fields', source/'jagged_engine_fields.py')
        self.adapter = self.load('jittor_verl.transfer_queue_tensors', source/'transfer_queue_tensors.py')
        paths = self.load('_HOST_tq_tensor_paths', here/'_paths.py')
        public = types.ModuleType('_HOST_tq_tensor_compat'); public.__path__ = [str(paths.compat_source())]
        sys.modules[public.__name__] = public
        import importlib
        self.patcher = importlib.import_module(public.__name__+'.module_patcher')
        self.native = types.ModuleType('jittor'); self.native.Var = Native; self.native.__path__ = []
        compat = types.ModuleType('jittor.compat'); compat.__path__ = []
        torch_module = types.ModuleType('jittor.compat.torch')
        torch_module.nested_tensor_type = lambda: Nested
        self.metadata_modules = {'jittor': self.native, 'jittor.compat': compat,
                                 'jittor.compat.torch': torch_module}
        sys.modules.update(self.metadata_modules)
        self.torch = types.SimpleNamespace(Tensor=Tensor)
        for name in ('bool','uint8','int8','int16','int32','int64','float16',
                     'bfloat16','float32','float64','complex64','complex128'):
            setattr(self.torch, name, name)
        self.projections = []
        def as_tensor(value, *, dtype, device):
            self.projections.append((value, dtype, device))
            return Tensor(value.shape, dtype, device, value.requires_grad, value.pointer, value.label)
        self.torch.as_tensor = as_tensor
        self.original_import = builtins.__import__
        def guarded_import(name, *args, **kwargs):
            if name == 'torch' or (name.startswith('jittor') and not name.startswith('jittor_verl')):
                if name not in self.metadata_modules or sys.modules.get(name) is not self.metadata_modules[name]:
                    raise AssertionError('HOST must not import a real framework: '+name)
            return self.original_import(name, *args, **kwargs)
        self.import_guard = patch('builtins.__import__', guarded_import); self.import_guard.start()
        self.version_patch = patch.object(metadata, 'version', side_effect=lambda name:
            '0.1.9' if name == 'transferqueue' else 'HOST-unrelated')
        self.version_patch.start()
        for name, version in [('verl','0.9.1'),('transfer_queue','0.1.9')]:
            root = types.ModuleType(name); root.__version__ = version; root.__path__ = []
            sys.modules[name] = root
        os.environ[self.adapter.FLAG] = '1'
        self.schema = self.make_module(self.adapter.SCHEMA, 'transferqueue_metadata.original.txt')
        self.manager = self.make_module(self.adapter.MANAGER, 'transferqueue_simple_storage_manager.original.txt')
        self.updater = self.make_module(self.adapter.UPDATER, 'verl_transferqueue_utils.original.txt')

    @staticmethod
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module
        spec.loader.exec_module(module); return module

    def make_module(self, name, fixture):
        filename = self.root/(fixture+'.py'); shutil.copyfile(self.fixture/fixture, filename)
        module = types.ModuleType(name); module.__file__ = str(filename)
        module.__package__ = name.rpartition('.')[0]
        module.torch = self.torch; module.NonTensorData = NonTensorData
        module.NonTensorStack = NonTensorStack; module.TensorDict = Batch
        module.itemgetter = itemgetter; module.time = time
        module.os = os
        module.logger = types.SimpleNamespace(info=lambda *a, **k: None,
                                             warning=lambda *a, **k: None)
        owner_name, function_name, defaults = self.adapter.SPECS[name]
        code = self.adapter._original_code(filename.read_bytes(), str(filename), owner_name, function_name)
        fn = types.FunctionType(code, vars(module), function_name, defaults)
        if owner_name:
            owner = type(owner_name, (), {'__module__': name, function_name: staticmethod(fn)})
            setattr(module, owner_name, owner)
        else: setattr(module, function_name, fn)
        sys.modules[name] = module; return module

    def replace(self, owner, name, replacement, original):
        self.handles.append(self.patcher.patch_method(owner, name, replacement, expected=original))

    def tearDown(self):
        for handle in reversed(self.handles): self.patcher.restore_method(handle)
        self.version_patch.stop(); self.import_guard.stop()
        for name in tuple(sys.modules):
            if name not in self.modules: del sys.modules[name]
        sys.modules.update(self.modules)
        sys.meta_path[:] = self.meta_path; sys.path[:] = self.sys_path
        os.environ.clear(); os.environ.update(self.environment); self.tmp.cleanup()

    def cold_root(self, version='0.9.1'):
        """Real public loader executes pinned root, not original Torch imports.

        The child loader compiles the complete licensed upstream source and
        installs only its original method bytecode with metadata-only globals.
        The complete original root actually reads its version file after its
        protocol imports that child. No runtime version is prefilled.
        """
        for name in tuple(sys.modules):
            if name == 'verl' or name.startswith('verl.'):
                del sys.modules[name]
        package = self.root/'cold'/'verl'
        (package/'utils').mkdir(parents=True, exist_ok=True)
        (package/'version').mkdir(exist_ok=True)
        shutil.copyfile(self.fixture/'verl_root.original.txt', package/'__init__.py')
        shutil.copyfile(self.fixture/'verl_transferqueue_utils.original.txt',
                        package/'utils/transferqueue_utils.py')
        (package/'utils/__init__.py').write_text('')
        (package/'version/version').write_text(version+'\n')
        (package/'utils/device.py').write_text('is_npu_available = False\n')
        (package/'utils/import_utils.py').write_text(
            'def import_external_libs(modules):\n raise AssertionError("HOST plugins stay disabled")\n')
        (package/'utils/logging_utils.py').write_text(
            'import sys\nimport _HOST_tq_root_events as events\n'
            'def set_basic_config(level):\n'
            ' events.items.append(("root_version_read", sys.modules["verl"].__version__))\n')
        (package/'protocol.py').write_text(
            'import sys\nimport _HOST_tq_root_events as events\n'
            'events.items.append(("protocol_before_version", "__version__" in vars(sys.modules["verl"])))\n'
            'from .utils import transferqueue_utils\n'
            '_async_update_meta_with_output = transferqueue_utils._async_update_meta_with_output\n'
            'events.items.append(("updater_loaded_before_version", "__version__" in vars(sys.modules["verl"])))\n'
            'class DataProto: pass\n')
        self.root_events = []
        events = types.ModuleType('_HOST_tq_root_events'); events.items = self.root_events
        sys.modules[events.__name__] = events
        packaging = types.ModuleType('packaging'); packaging.__path__ = []
        version_module = types.ModuleType('packaging.version')
        def forbidden_parse(value): raise AssertionError('NPU-only parse must not run')
        version_module.parse = forbidden_parse; packaging.version = version_module
        sys.modules['packaging'], sys.modules['packaging.version'] = packaging, version_module
        adapter, host = self.adapter, self
        class UpdaterLoader(importlib.abc.Loader):
            def create_module(self, spec): return None
            def exec_module(self, module):
                filename = Path(module.__file__)
                code = adapter._original_code(filename.read_bytes(),str(filename),None,
                                                '_async_update_meta_with_output')
                module.torch = host.torch; module.NonTensorData = NonTensorData
                module.NonTensorStack = NonTensorStack; module.TensorDict = Batch
                module.time, module.os = time, os
                module.logger = types.SimpleNamespace(info=lambda *a, **k: None)
                module._async_update_meta_with_output = types.FunctionType(
                    code,vars(module),'_async_update_meta_with_output',(None,))
        class UpdaterFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == adapter.UPDATER:
                    return importlib.util.spec_from_file_location(fullname,
                        package/'utils/transferqueue_utils.py',loader=UpdaterLoader())
                return None
        sys.meta_path.insert(0,UpdaterFinder());sys.path.insert(0,str(package.parent))
        os.environ.update(VERL_USE_EXTERNAL_PLUGINS='none',VERL_USE_EXTERNAL_MODULES='',
                          VERL_USE_MODELSCOPE='False')
        self.adapter.register(self.patcher.register_module_patch)
        self.patcher.install_module_patches(load_entry_points=False)
        return package

    def test_cold_public_root_loader_defers_patch_until_real_version_assignment(self):
        self.cold_root(); root=importlib.import_module('verl')
        child=sys.modules[self.adapter.UPDATER]
        self.assertEqual(self.root_events[:3],[('protocol_before_version',False),
            ('updater_loaded_before_version',False),('root_version_read','0.9.1')])
        gates=[entry for entry in self.root_events if entry[0]=='strict_version_gate']
        self.assertGreaterEqual(len(gates),2)
        self.assertTrue(all(entry[1:]==('0.9.1',True) for entry in gates))
        self.assertFalse(root.__spec__._initializing)
        self.assertFalse(child.__spec__._initializing)
        self.assertTrue(hasattr(child._async_update_meta_with_output,'__wrapped__'))
        self.assertIs(sys.modules['verl.protocol']._async_update_meta_with_output,
                      child._async_update_meta_with_output)
        self.assertFalse(self.adapter.patch_verl_root(root))

    def test_cold_loader_unknown_version_and_original_root_source_fail_closed(self):
        package=self.cold_root(version='0.9.2')
        with self.assertRaises(self.Unsupported):importlib.import_module('verl')
        self.assertIn(('root_version_read','0.9.2'),self.root_events)
        for name in tuple(sys.modules):
            if name=='verl' or name.startswith('verl.'):del sys.modules[name]
        (package/'version/version').write_text('0.9.1\n')
        filename=package/'__init__.py'
        filename.write_bytes(filename.read_bytes()+b'\n# HOST changed original root\n')
        with self.assertRaises(self.Unsupported):importlib.import_module('verl')

    def test_warm_root_rejects_missing_version_or_foreign_incomplete_child(self):
        self.cold_root();root=importlib.import_module('verl')
        child=sys.modules[self.adapter.UPDATER]
        root.__version__=None
        with self.assertRaises(self.Unsupported):self.adapter.patch_verl_root(root)
        del root.__version__
        with self.assertRaises(self.Unsupported):self.adapter.patch_verl_root(root)
        root.__version__='0.9.1'
        del sys.modules[self.adapter.UPDATER]
        with self.assertRaises(self.Unsupported):self.adapter.patch_verl_root(root)
        sys.modules[self.adapter.UPDATER]=child
        filename=child.__file__;child.__file__=str(self.root/'foreign-updater.py')
        with self.assertRaises(self.Unsupported):self.adapter.patch_verl_root(root)
        child.__file__=filename;child.__spec__._initializing=True
        with self.assertRaises(self.Unsupported):self.adapter.patch_verl_root(root)
        child.__spec__._initializing=False
        self.assertFalse(self.adapter.patch_verl_root(root))

    def test_source_pins_and_exact_three_owned_targets(self):
        self.assertEqual(set(self.adapter.PINS), {self.adapter.UPDATER,self.adapter.SCHEMA,self.adapter.MANAGER})
        for module in (self.schema,self.manager,self.updater):
            with self.subTest(module=module.__name__):
                self.assertTrue(self.adapter.patch_module(module))
                self.assertFalse(self.adapter.patch_module(module))

    def test_canonical_nested_is_not_forged_into_public_tensor(self):
        value = Nested(); before = Tensor.__dict__.copy()
        self.assertFalse(isinstance(value, Tensor))
        self.assertTrue(self.adapter._is_transport_tensor(value, self.torch))
        self.assertEqual(Tensor.__dict__, before)
        self.assertFalse(self.adapter._is_transport_tensor(object(), self.torch))

    def test_schema_uses_actual_rows_and_real_tensor_flags(self):
        value = Nested(); data = Batch({'log_probs': value})
        with self.assertRaises(TypeError): self.schema.extract_field_schema(data)
        self.adapter.patch_module(self.schema)
        result = self.schema.extract_field_schema(data)['log_probs']
        self.assertEqual(result, {'dtype':'float16','shape':(3,), 'is_nested':True,
                                 'is_non_tensor':False,'per_sample_shapes':[(3,),(5,)]})
        self.assertIs(data['log_probs'], value)
        self.assertEqual(self.projections[0], (value.rows[0], 'float16', 'cuda:1'))

    def test_schema_normal_tensor_original_path_and_alias_rollback(self):
        original = self.schema.extract_field_schema
        alias = types.ModuleType('transfer_queue._HOST_schema_alias')
        alias.extract_field_schema = original; sys.modules[alias.__name__] = alias
        data = Batch({'dense':Tensor((2,4))})
        before = original(data)
        self.adapter.patch_module(self.schema)
        self.assertEqual(self.schema.extract_field_schema(data), before)
        self.assertIs(alias.extract_field_schema, self.schema.extract_field_schema)
        for handle in reversed(self.handles): self.patcher.restore_method(handle)
        self.handles.clear()
        self.assertIs(alias.extract_field_schema, original)
        self.assertIs(self.schema.extract_field_schema, original)

    def test_manager_selection_preserves_requested_order_and_duplicates(self):
        value = Nested(); self.adapter.patch_module(self.manager)
        fn = self.manager.AsyncSimpleStorageManager._select_by_positions
        rows = fn(value, [1,0,1])
        self.assertEqual([row.label for row in rows], ['second','first','second'])
        self.assertEqual([row.pointer for row in rows], [202,101,202])
        self.assertTrue(all(isinstance(row, Tensor) for row in rows))
        self.assertEqual(fn(value, [0])[0].label, 'first')
        with self.assertRaises(ValueError): fn(value, [])
        with self.assertRaises(IndexError): fn(value, [9])

    def test_manager_dense_and_nontensor_paths_remain_original(self):
        owner = self.manager.AsyncSimpleStorageManager
        dense = Tensor((4,3)); original = owner._select_by_positions
        dense_expected = original(dense, [0,1]); nontensor = NonTensorStack('a','b')
        expected = original(nontensor,[1]).tolist()
        self.adapter.patch_module(self.manager)
        self.assertEqual(owner._select_by_positions(dense,[0,1]), dense_expected)
        self.assertEqual(owner._select_by_positions(nontensor,[1]).tolist(), expected)

    def test_projection_reuses_frontend_or_validates_explicit_native_owner(self):
        dense = Tensor(); self.assertIs(self.adapter._project_tensor(dense,self.torch),dense)
        native = Native(pointer=919)
        out = self.adapter._project_tensor(native,self.torch)
        self.assertIsInstance(out,Tensor); self.assertEqual(out.pointer,919)
        self.assertEqual(self.projections,[(native,'float16','cuda:1')])
        with self.assertRaises(TypeError): self.adapter._project_tensor(object(),self.torch)

    def test_rows_keep_existing_frontend_list_and_reject_trainable_native(self):
        rows=[Tensor(),Tensor(pointer=9)]
        self.assertIs(self.adapter._project_rows(rows,self.torch),rows)
        with self.assertRaises(ValueError):
            self.adapter._project_tensor(Native(grad=True),self.torch)

    def test_canonical_geometry_rejects_holes_bad_offsets_and_changed_rows(self):
        def bad_end(value): value.offset_buffer.integers=[0,3,7]
        def decreasing(value): value.offset_buffer.integers=[0,6,4]
        def nonzero_start(value): value.offset_buffer.integers=[1,3,8]
        def bad_dtype(value): value.offset_buffer.dtype='float32'
        def grad_metadata(value): value.offset_buffer.requires_grad=True
        def holes(value): value.length_buffer=Native((2,),'int64','cpu',integers=[2,5])
        def row_device(value): value.rows[0].device='cpu'
        def row_dtype(value): value.rows[0].dtype='float32'
        def row_length(value): value.rows[0].shape=(4,)
        def row_grad(value): value.rows[0].requires_grad=True
        def packed_grad(value): value.buffer.requires_grad=True
        for change in (bad_end,decreasing,nonzero_start,bad_dtype,grad_metadata,
                       holes,row_device,row_dtype,row_length,row_grad,packed_grad):
            with self.subTest(change=change.__name__):
                value=Nested();change(value)
                with self.assertRaises(ValueError):self.adapter._qualified_nested(value,self.torch)
        with self.assertRaises(TypeError):self.adapter._qualified_nested(Tensor(),self.torch)

    def test_projection_rejects_storage_device_dtype_gradient_shape_changes(self):
        native = Native()
        for attribute, changed in [('pointer',999),('device','cpu'),('dtype','float32'),
                                   ('requires_grad',True),('shape',(99,))]:
            with self.subTest(attribute=attribute):
                def malformed(value, *, dtype, device, key=attribute, replacement=changed):
                    result = Tensor(value.shape,dtype,device,value.requires_grad,value.pointer)
                    setattr(result,key,replacement); return result
                self.torch.as_tensor = malformed
                with self.assertRaises(ValueError): self.adapter._project_tensor(native,self.torch)

    def test_updater_delegates_real_field_selection_once_metadata_separate(self):
        self.adapter.patch_module(self.updater); calls=[]
        meta=types.SimpleNamespace(extra_info=None)
        class Client:
            async def async_put(client_self, *, data, metadata):
                calls.append((data,metadata)); return metadata
        self.updater.tq=types.SimpleNamespace(get_client=lambda:Client())
        value=Nested(); data=Batch({'log_probs':value,'metric':NonTensorData({'seen':2})})
        result=asyncio.run(self.updater._async_update_meta_with_output(data,meta,'HOST'))
        self.assertIs(result,meta); self.assertEqual(len(calls),1)
        self.assertIs(calls[0][0]['log_probs'],value); self.assertNotIn('metric',calls[0][0])
        self.assertEqual(meta.extra_info,{'metric':{'seen':2}})
        with self.assertRaises(ValueError):
            asyncio.run(self.updater._async_update_meta_with_output(Batch({'bad':object()}),meta))

    def test_unknown_versions_source_owner_and_runtime_fail_closed(self):
        for module in (self.schema,self.manager,self.updater):
            with self.subTest(module=module.__name__):
                filename=Path(module.__file__); original=filename.read_bytes()
                filename.write_bytes(original+b'\n# HOST changed source\n')
                with self.assertRaises(self.Unsupported): self.adapter.patch_module(module)
                filename.write_bytes(original)
        with patch.object(metadata,'version',return_value='0.1.10'):
            with self.assertRaises(self.Unsupported): self.adapter.patch_module(self.schema)
        unknown=types.ModuleType('transfer_queue._HOST_unknown');sys.modules[unknown.__name__]=unknown
        with self.assertRaises(self.Unsupported):self.adapter.patch_module(unknown)
        self.schema.extract_field_schema.__defaults__=(None,)
        with self.assertRaises(self.Unsupported):self.adapter.patch_module(self.schema)

    def test_external_replacement_and_owned_defaults_are_not_overwritten(self):
        self.adapter.patch_module(self.schema); owned=self.schema.extract_field_schema
        owned.__defaults__=(None,)
        with self.assertRaises(self.Unsupported):self.adapter.patch_module(self.schema)
        owned.__defaults__=None
        external=lambda data: {'external':True}
        self.schema.extract_field_schema=external
        with self.assertRaises(self.Unsupported):self.adapter.patch_module(self.schema)
        self.assertIs(self.schema.extract_field_schema,external)

    def test_invalid_flag_off_mode_and_root_lifecycle_registration(self):
        os.environ[self.adapter.FLAG]='0'
        self.assertFalse(self.adapter.patch_module(self.schema))
        seen=[];self.adapter.register(lambda name,callback:seen.append((name,callback)))
        self.assertEqual(seen,[])
        os.environ[self.adapter.FLAG]='invalid'
        with self.assertRaises(self.Unsupported):self.adapter.register(lambda *a:None)
        os.environ[self.adapter.FLAG]='1'
        self.adapter.register(lambda name,callback:seen.append((name,callback)))
        self.assertEqual([name for name,_ in seen], [self.adapter.SCHEMA,self.adapter.MANAGER,'verl'])
        self.assertNotIn(self.adapter.UPDATER,[name for name,_ in seen])
        del sys.modules['verl'].__version__
        with self.assertRaises(self.Unsupported):self.adapter.patch_verl_root(sys.modules['verl'])


if __name__ == '__main__': unittest.main()
