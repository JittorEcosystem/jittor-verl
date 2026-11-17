"""HOST metadata/source contracts only; real tensor qualification is on58."""
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest


class Dense:
    def __init__(self, values, dtype='bool', device='cuda:0', grad=False, rank=1):
        self.values, self.dtype, self.device, self.requires_grad, self.rank = values, dtype, device, grad, rank
    def dim(self): return self.rank


class TestPositionIndices(unittest.TestCase):
    @staticmethod
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec); sys.modules[name] = module
        spec.loader.exec_module(module); return module

    def setUp(self):
        self.modules, self.env = dict(sys.modules), dict(os.environ)
        self.temp = tempfile.TemporaryDirectory(prefix='HOST-position-indices-')
        self.root = Path(self.temp.name); here = Path(__file__).resolve().parent
        product = here.parent/'jittor_verl'
        package = types.ModuleType('jittor_verl'); package.__path__ = []; sys.modules[package.__name__] = package
        common = self.load('jittor_verl._common', product/'_common.py')
        positions = types.ModuleType('jittor_verl.jagged_positions')
        positions._position_is_dense = lambda value, torch: isinstance(value, Dense)
        positions._position_requires_grad = lambda value, torch: value.requires_grad
        positions._ragged_dimension = lambda *args: False
        sys.modules[positions.__name__] = positions
        self.load('jittor_verl.jagged_loss_mask', product/'jagged_loss_mask.py')
        self.load('jittor_verl.jagged_engine_fields', product/'jagged_engine_fields.py')
        self.bridge = self.load('jittor_verl.rope_position_indices', product/'rope_position_indices.py')
        paths = self.load('_position_indices_paths', here/'_paths.py')
        public = types.ModuleType('_HOST_position_public'); public.__path__ = [str(paths.compat_source())]
        sys.modules[public.__name__] = public
        self.patcher = importlib.import_module(public.__name__+'.module_patcher'); self.handles = []
        def replace(owner, name, new, expected):
            self.handles.append(self.patcher.patch_method(owner, name, new, expected=expected))
        common.replace = self.bridge.replace = replace
        for name, version in (('verl', '0.9.1'), ('transformers', '5.9.0')):
            module = types.ModuleType(name); module.__version__ = version; module.__path__ = []
            sys.modules[name] = module
        self.targets = []
        for module_name, spec in self.bridge.SPECS.items():
            package, version, digest, owner_name, name, defaults, expression, index = spec
            source_name = 'qwen3_vl_position.original.txt' if module_name == self.bridge.HF else 'verl_agent_loop.original.txt'
            filename = self.root/source_name; shutil.copyfile(here/'fixtures'/source_name, filename)
            module = types.ModuleType(module_name); module.__file__ = str(filename); sys.modules[module_name] = module
            code = self.bridge._original_code(filename.read_bytes(), str(filename), owner_name, name)
            function = types.FunctionType(code, vars(module), name, defaults)
            owner = type(owner_name, (), {name: function}); owner.__module__ = module_name
            setattr(module, owner_name, owner); self.targets.append((module, owner, name, function))
        self.torch = types.SimpleNamespace(bool='bool', int32='int32', int64='int64')
        self.torch.nonzero = lambda mask, as_tuple: (Dense([i for i,v in enumerate(mask.values) if v], 'int64', mask.device),)
        os.environ[self.bridge.FLAG] = '1'

    def tearDown(self):
        for handle in reversed(self.handles): self.patcher.restore_method(handle)
        for name in tuple(sys.modules):
            if name not in self.modules: del sys.modules[name]
        sys.modules.update(self.modules); os.environ.clear(); os.environ.update(self.env); self.temp.cleanup()

    def test_integer_coordinates_keep_order_and_device(self):
        for device in ('cpu', 'cuda:1'):
            mask = Dense([False, True, False, True, True], device=device)
            result = self.bridge._boolean_positions(mask, self.torch)
            self.assertEqual(result.values, [1, 3, 4]); self.assertEqual(result.device, device)
            self.assertEqual(mask.values, [False, True, False, True, True])
        for change in ({'dtype':'int64'}, {'rank':2}, {'grad':True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.bridge._boolean_positions(Dense([True], **change), self.torch)

    def test_public_nonzero_contract_errors_propagate(self):
        mask = Dense([True])
        self.torch.nonzero = lambda *a, **k: [Dense([0], 'int64')]
        with self.assertRaises(ValueError): self.bridge._boolean_positions(mask, self.torch)
        self.torch.nonzero = lambda *a, **k: (Dense([0], 'int64', 'cpu'),)
        with self.assertRaises(ValueError): self.bridge._boolean_positions(mask, self.torch)
        def fail(*args, **kwargs): raise RuntimeError('original public nonzero failure')
        self.torch.nonzero = fail
        with self.assertRaisesRegex(RuntimeError, 'original public nonzero'): self.bridge._boolean_positions(mask, self.torch)

    def test_exact_source_code_owner_idempotence_and_rollback(self):
        for module, owner, name, original in self.targets:
            self.assertTrue(self.bridge.patch_module(module)); replacement = getattr(owner, name)
            self.assertIs(replacement.__wrapped__, original); self.assertIs(replacement.__globals__, vars(module))
            self.assertIs(replacement.__defaults__, original.__defaults__)
            self.assertEqual(tuple(c.cell_contents for c in replacement.__closure__), (self.bridge._boolean_positions,))
            self.assertFalse(self.bridge.patch_module(module))
        for handle in reversed(self.handles): self.patcher.restore_method(handle)
        self.handles = []
        for module, owner, name, original in self.targets: self.assertIs(getattr(owner,name), original)

    def test_version_source_external_owner_and_registration(self):
        module, owner, name, original = self.targets[0]
        sys.modules['transformers'].__version__ = 'unknown'
        with self.assertRaises(self.bridge.UnsupportedAdapterVersion): self.bridge.patch_module(module)
        sys.modules['transformers'].__version__ = '5.9.0'
        setattr(owner, name, lambda *args: None)
        with self.assertRaises(self.bridge.UnsupportedAdapterVersion): self.bridge.patch_module(module)
        setattr(owner, name, original)
        Path(module.__file__).write_text('# changed\n'+Path(module.__file__).read_text())
        with self.assertRaises(self.bridge.UnsupportedAdapterVersion): self.bridge.patch_module(module)
        calls = []; self.bridge.register(lambda *args: calls.append(args))
        self.assertEqual([a[0] for a in calls], list(self.bridge.SPECS))
        self.assertEqual(self.handles, [])
        os.environ[self.bridge.FLAG] = '0'; self.assertFalse(self.bridge.patch_module(module))


if __name__ == '__main__': unittest.main()
