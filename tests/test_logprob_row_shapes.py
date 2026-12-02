"""HOST-only row-shape/owner contracts. No framework, numerical or VJP execution."""
import ast
import builtins
import copy
import importlib
import importlib.abc
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest


class Shape:
    def __init__(self, shape, dtype='float32', device='cuda:0', grad=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device
        self.gradient_provenance = object() if grad is None else grad
        self.reshape_calls = []
    def dim(self): return len(self.shape)
    def reshape(self, shape):
        self.reshape_calls.append(tuple(shape))
        return Shape(shape, self.dtype, self.device, self.gradient_provenance)


class TestLogprobRowShapes(unittest.TestCase):
    def setUp(self):
        self.old_modules = dict(sys.modules)
        self.old_meta_path, self.old_sys_path = list(sys.meta_path), list(sys.path)
        self.old_environment = dict(os.environ)
        self.old_flag = os.environ.pop('JITTOR_VERL_LOGPROB_ROW_SHAPES', None)
        os.environ.pop('JITTOR_VERL_LOGPROB_FP16_VECTOR', None)
        self.temp = tempfile.TemporaryDirectory(prefix='HOST-row-shape-'); self.root = Path(self.temp.name)
        here = Path(__file__).resolve().parent
        product = next(path for path in [here.parent/'jittor_verl', here.parent/'product/jittor_verl']
                       if (path/'logprob_row_shapes.py').is_file())
        package = types.ModuleType('jittor_verl'); package.__path__ = []; sys.modules[package.__name__] = package
        common = types.ModuleType('jittor_verl._common')
        class Unsupported(ImportError): pass
        self.Unsupported = common.UnsupportedAdapterVersion = Unsupported
        def version(name, versions):
            root = sys.modules[name]
            actual = getattr(root, '__version__', None)
            if hasattr(self, 'root_events'):
                self.root_events.append(('strict_version_gate', actual,
                    getattr(getattr(root, '__spec__', None), '_initializing', None)))
            if actual not in versions: raise Unsupported('unsupported exact version')
        def required(fn): fn._jittor_required_patch = True; return fn
        common.require_version, common.required_patch = version, required
        common.replace = self.replace
        def aliases(prefix, name, original, replacement):
            for path, module in tuple(sys.modules.items()):
                if module is not None and (path == prefix or path.startswith(prefix + '.')) and vars(module).get(name) is original:
                    self.replace(module, name, replacement, original)
        common.replace_bound_aliases = aliases; sys.modules[common.__name__] = common
        positions = types.ModuleType('jittor_verl.jagged_positions')
        positions._position_is_dense = lambda value, torch: False
        positions._position_requires_grad = lambda value, torch: (_ for _ in ()).throw(AssertionError('HOST must not execute tensor code'))
        positions._ragged_dimension = lambda size, torch: False
        sys.modules[positions.__name__] = positions
        self.load('jittor_verl.jagged_loss_mask', product/'jagged_loss_mask.py')
        self.adapter = self.load('jittor_verl.logprob_row_shapes', product/'logprob_row_shapes.py')
        paths = self.load('_row_shape_host_paths', here/'_paths.py')
        public = types.ModuleType('_row_shape_host_compat'); public.__path__ = [str(paths.compat_source())]
        sys.modules[public.__name__] = public
        self.patcher = importlib.import_module(public.__name__ + '.module_patcher'); self.handles = []
        verl = types.ModuleType('verl'); verl.__version__ = '0.9.1'; sys.modules['verl'] = verl
        self.source = here/'fixtures/verl_torch_functional.original.txt'
        self.module = self.make_module()
        alias = types.ModuleType('verl._HOST_row_alias'); alias.logprobs_from_logits_v2 = self.module.logprobs_from_logits_v2
        sys.modules[alias.__name__] = alias; self.alias = alias

    @staticmethod
    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path); module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module; spec.loader.exec_module(module); return module

    def make_module(self):
        filename = self.root/'torch_functional.py'; shutil.copyfile(self.source, filename)
        module = types.ModuleType(self.adapter.MODULE); module.__file__ = str(filename)
        code = self.adapter._original_code(filename.read_bytes(), str(filename))
        module.logprobs_from_logits_v2 = types.FunctionType(code, vars(module), self.adapter.FUNCTION)
        sys.modules[module.__name__] = module
        return module

    def replace(self, owner, name, replacement, original):
        self.handles.append(self.patcher.patch_method(owner, name, replacement, expected=original))

    def tearDown(self):
        for handle in reversed(self.handles): self.patcher.restore_method(handle)
        for name in tuple(sys.modules):
            if name not in self.old_modules: del sys.modules[name]
        sys.modules.update(self.old_modules)
        sys.meta_path[:] = self.old_meta_path
        sys.path[:] = self.old_sys_path
        os.environ.clear(); os.environ.update(self.old_environment)
        os.environ.pop(self.adapter.FLAG, None)
        if self.old_flag is not None: os.environ[self.adapter.FLAG] = self.old_flag
        self.temp.cleanup()

    def cold_package(self, version='0.9.1'):
        """Execute complete original root through the real public patch loader.

        Its protocol/dependency fixtures only model imports. The functional
        loader compiles pinned original bytecode without executing Torch imports.
        The root itself really reads its version file; no __version__ is seeded.
        """
        for name in tuple(sys.modules):
            if name == 'verl' or name.startswith('verl.'):
                del sys.modules[name]
        package = self.root/'cold'/'verl'
        (package/'utils').mkdir(parents=True, exist_ok=True)
        (package/'version').mkdir()
        shutil.copyfile(self.source.with_name('verl_root.original.txt'), package/'__init__.py')
        shutil.copyfile(self.source, package/'utils/torch_functional.py')
        (package/'utils/__init__.py').write_text('')
        (package/'version/version').write_text(version + '\n')
        (package/'utils/device.py').write_text('is_npu_available = False\n')
        (package/'utils/import_utils.py').write_text(
            'def import_external_libs(modules):\n raise AssertionError("HOST plugins must stay disabled")\n')
        (package/'utils/logging_utils.py').write_text(
            'import sys\nimport _HOST_row_root_events as events\n'
            'def set_basic_config(level):\n'
            ' events.items.append(("root_version_read", sys.modules["verl"].__version__))\n')
        (package/'protocol.py').write_text(
            'import sys\nimport _HOST_row_root_events as events\n'
            'events.items.append(("protocol_before_version", "__version__" in vars(sys.modules["verl"])))\n'
            'from .utils import torch_functional\n'
            'logprobs_from_logits_v2 = torch_functional.logprobs_from_logits_v2\n'
            'events.items.append(("functional_loaded_before_version", "__version__" in vars(sys.modules["verl"])))\n'
            'class DataProto: pass\n')
        self.root_events = []
        events = types.ModuleType('_HOST_row_root_events'); events.items = self.root_events
        sys.modules[events.__name__] = events
        # No real packaging/Torch/NumPy initializer is needed by this HOST import.
        packaging = types.ModuleType('packaging'); packaging.__path__ = []
        version_module = types.ModuleType('packaging.version')
        version_module.parse = lambda value: (_ for _ in ()).throw(AssertionError('NPU-only parse must not run'))
        packaging.version = version_module
        sys.modules['packaging'], sys.modules['packaging.version'] = packaging, version_module
        adapter = self.adapter
        class FunctionalLoader(importlib.abc.Loader):
            def create_module(self, spec): return None
            def exec_module(self, module):
                filename = Path(module.__file__)
                code = adapter._original_code(filename.read_bytes(), str(filename))
                module.logprobs_from_logits_v2 = types.FunctionType(code, vars(module), adapter.FUNCTION)
        class FunctionalFinder(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == adapter.MODULE:
                    return importlib.util.spec_from_file_location(fullname, package/'utils/torch_functional.py',
                                                                 loader=FunctionalLoader())
                return None
        sys.meta_path.insert(0, FunctionalFinder())
        sys.path.insert(0, str(package.parent))
        os.environ['VERL_USE_EXTERNAL_PLUGINS'] = 'none'
        os.environ['VERL_USE_EXTERNAL_MODULES'] = ''
        os.environ['VERL_USE_MODELSCOPE'] = 'False'
        os.environ[adapter.FLAG] = '1'
        adapter.register(self.patcher.register_module_patch)
        self.patcher.install_module_patches(load_entry_points=False)
        return package

    def test_real_public_loader_waits_for_original_root_version_after_cold_child_import(self):
        self.cold_package()
        root = importlib.import_module('verl')
        functional = sys.modules[self.adapter.MODULE]
        self.assertEqual(root.__version__, '0.9.1')
        self.assertEqual(self.root_events[:3], [('protocol_before_version', False),
                        ('functional_loaded_before_version', False), ('root_version_read', '0.9.1')])
        gates = [event for event in self.root_events if event[0] == 'strict_version_gate']
        self.assertGreaterEqual(len(gates), 2)
        self.assertTrue(all(event[1:] == ('0.9.1', True) for event in gates))
        self.assertFalse(root.__spec__._initializing)
        self.assertFalse(functional.__spec__._initializing)
        self.assertTrue(hasattr(functional.logprobs_from_logits_v2, '__wrapped__'))
        self.assertIs(sys.modules['verl.protocol'].logprobs_from_logits_v2, functional.logprobs_from_logits_v2)
        self.assertFalse(self.adapter.patch_root(root))
        self.assertEqual(set(self.patcher.registered_module_patches()), {'verl'})

    def test_real_loader_unknown_version_or_root_source_is_rejected_without_fallback(self):
        package = self.cold_package(version='0.9.2')
        with self.assertRaises(self.Unsupported): importlib.import_module('verl')
        self.assertIn(('root_version_read', '0.9.2'), self.root_events)
        self.assertTrue(any(event[:2] == ('strict_version_gate', '0.9.2') for event in self.root_events))
        # Change only source after resetting the genuine completed import flow.
        for name in tuple(sys.modules):
            if name == 'verl' or name.startswith('verl.'):
                del sys.modules[name]
        (package/'version/version').write_text('0.9.1\n')
        root_file = package/'__init__.py'
        root_file.write_bytes(root_file.read_bytes() + b'\n# unknown root source\n')
        with self.assertRaises(self.Unsupported): importlib.import_module('verl')

    def test_warm_root_unknown_version_missing_or_foreign_functional_and_loader_fail_closed(self):
        self.cold_package(); root = importlib.import_module('verl')
        functional = sys.modules[self.adapter.MODULE]
        root.__version__ = None
        with self.assertRaises(self.Unsupported): self.adapter.patch_root(root)
        del root.__version__
        with self.assertRaises(self.Unsupported): self.adapter.patch_root(root)
        root.__version__ = '0.9.1'
        del sys.modules[self.adapter.MODULE]
        with self.assertRaises(self.Unsupported): self.adapter.patch_root(root)
        sys.modules[self.adapter.MODULE] = functional
        original_file = functional.__file__
        functional.__file__ = str(self.root/'foreign.py')
        with self.assertRaises(self.Unsupported): self.adapter.patch_root(root)
        functional.__file__ = original_file
        functional.__spec__._initializing = True
        with self.assertRaises(self.Unsupported): self.adapter.patch_root(root)
        functional.__spec__._initializing = False
        original_loader = root.__loader__; root.__loader__ = object()
        with self.assertRaises(self.Unsupported): self.adapter.patch_root(root)
        root.__loader__ = original_loader
        self.assertFalse(self.adapter.patch_root(root))

    def test_normal_row_geometry_is_identity_without_reshape(self):
        for shape in ((821,), (1,), (2, 5)):
            with self.subTest(shape=shape):
                values, labels = Shape(shape), Shape(shape, 'int64')
                self.assertIs(self.adapter._normalize_row_reduction(values, labels), values)
                self.assertEqual(values.reshape_calls, [])

    def test_only_independent_scalar_row_terminal_dimension_is_removed(self):
        for count in (1, 3, 821):
            with self.subTest(count=count):
                values, labels = Shape((count, 1)), Shape((count,), 'int64')
                result = self.adapter._normalize_row_reduction(values, labels)
                self.assertEqual(result.shape, labels.shape)
                self.assertEqual((result.dtype, result.device), (values.dtype, values.device))
                self.assertIs(result.gradient_provenance, values.gradient_provenance)
                self.assertEqual(values.reshape_calls, [(count,)])

    def test_broadcasted_square_or_arbitrary_equal_numel_geometry_not_flattened(self):
        cases = (((821, 821), (821,)), ((1, 821), (821,)), ((821, 1, 1), (821,)),
                 ((820, 1), (821,)), ((2, 5, 1), (2, 5)))
        for value_shape, label_shape in cases:
            with self.subTest(value_shape=value_shape, label_shape=label_shape):
                values = Shape(value_shape)
                with self.assertRaises(ValueError): self.adapter._normalize_row_reduction(values, Shape(label_shape, 'int64'))
                self.assertEqual(values.reshape_calls, [])
        with self.assertRaises(ValueError):
            self.adapter._normalize_row_reduction(Shape((3, 1), device='cuda:0'), Shape((3,), 'int64', 'cuda:1'))

    def test_public_reshape_error_or_changed_metadata_is_not_hidden(self):
        failure = RuntimeError('real public reshape failure')
        values, labels = Shape((3, 1)), Shape((3,), 'int64')
        def reject(shape): raise failure
        values.reshape = reject
        with self.assertRaises(RuntimeError) as actual: self.adapter._normalize_row_reduction(values, labels)
        self.assertIs(actual.exception, failure)
        for change in ('dtype', 'device', 'shape'):
            def wrong(shape):
                return Shape((3, 1) if change == 'shape' else shape,
                             'float16' if change == 'dtype' else 'float32',
                             'cpu' if change == 'device' else 'cuda:0')
            values.reshape = wrong
            with self.assertRaises(ValueError): self.adapter._normalize_row_reduction(values, labels)

    def test_only_stack_consumer_changes_and_FP16_gather_and_subtraction_remain_original_AST(self):
        source = self.source.read_bytes(); original = self.module.logprobs_from_logits_v2
        captured = []
        def compiler(tree, *args, **kwargs):
            if isinstance(tree, ast.AST): captured.append(copy.deepcopy(tree))
            return builtins.compile(tree, *args, **kwargs)
        self.adapter.compile = compiler
        try: self.adapter._prepare(original, source, self.module.__file__)
        finally: del self.adapter.compile
        old = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == self.adapter.FUNCTION)
        new = captured[-1].body[0].body[0]
        self.assertEqual(ast.dump(ast.Module(body=new.body[1].orelse, type_ignores=[])),
                         ast.dump(ast.Module(body=old.body[1].orelse, type_ignores=[])))
        self.assertEqual(ast.dump(new.body[1].body[0]), ast.dump(old.body[1].body[0]))
        self.assertEqual(ast.dump(new.body[1].body[2]), ast.dump(old.body[1].body[2]))
        self.assertEqual(ast.dump(new.body[-1]), ast.dump(old.body[-1]))
        changed = new.body[1].body[1].value
        self.assertEqual(changed.func.id, '_jittor_normalize_rows')
        self.assertEqual(ast.dump(changed.args[0]), ast.dump(old.body[1].body[1].value))
        self.assertEqual(ast.dump(changed.args[1]), ast.dump(ast.Name(id='labels', ctx=ast.Load())))

    def test_default_off_and_strict_registration_version_and_source(self):
        calls = []; self.adapter.register(lambda *args: calls.append(args))
        self.assertEqual(calls, []); self.assertFalse(self.adapter.patch_functional(self.module))
        os.environ[self.adapter.FLAG] = '1'; self.adapter.register(lambda *args: calls.append(args))
        self.assertEqual(calls, [(self.adapter.ROOT, self.adapter.patch_root)])
        os.environ[self.adapter.FLAG] = 'bad'
        with self.assertRaises(self.Unsupported): self.adapter.register(lambda *args: None)
        os.environ[self.adapter.FLAG] = '1'
        filename = Path(self.module.__file__); filename.write_bytes(filename.read_bytes() + b'\n# foreign\n')
        with self.assertRaises(self.Unsupported): self.adapter.patch_functional(self.module)
        self.module = self.make_module(); sys.modules['verl'].__version__ = '0.9.2'
        with self.assertRaises(self.Unsupported): self.adapter.patch_functional(self.module)

    def test_fp16_vector_policy_is_separate_default_off_and_invalid_values_fail(self):
        self.assertFalse(self.adapter.fp16_vector_enabled())
        os.environ[self.adapter.FP16_VECTOR_FLAG] = '1'
        self.assertTrue(self.adapter.fp16_vector_enabled())
        os.environ[self.adapter.FP16_VECTOR_FLAG] = 'invalid'
        with self.assertRaises(self.Unsupported): self.adapter.fp16_vector_enabled()

    def test_fp16_vector_uses_one_public_softmax_gather_without_tensor_iteration(self):
        # HOST call-contract sentinels only: no framework or numeric execution.
        calls = []; logits = types.SimpleNamespace(dtype='f16'); result = object(); index = object()
        def unsqueeze(dim): calls.append(('unsqueeze', dim)); return index
        labels = types.SimpleNamespace(unsqueeze=unsqueeze)
        def to(*, dtype):
            calls.append(('to', dtype))
            return result
        def squeeze(dim):
            calls.append(('squeeze', dim))
            return types.SimpleNamespace(to=to)
        selected = types.SimpleNamespace(squeeze=squeeze)
        def gather(*, dim, index): calls.append(('gather', dim, index)); return selected
        row = types.SimpleNamespace(gather=gather)
        def log_softmax(value, dim): calls.append(('log_softmax', value, dim)); return row
        self.module.torch = types.SimpleNamespace(float32='f32', float64='f64', float16='f16')
        self.module.F = types.SimpleNamespace(log_softmax=log_softmax)
        replacement = self.adapter._prepare(self.module.logprobs_from_logits_v2,
            self.source.read_bytes(), self.module.__file__, vector_fp16=True)
        self.assertIs(replacement(logits, labels), result)
        self.assertEqual(calls, [('log_softmax', logits, -1), ('unsqueeze', -1),
                                 ('gather', -1, index), ('squeeze', -1), ('to', 'f16')])
        self.assertIn('zip', replacement.__code__.co_names)  # Original BF16 path is retained.

    def test_active_fp16_vector_policy_cannot_silently_change_on_reentry(self):
        os.environ[self.adapter.FLAG] = '1'; os.environ[self.adapter.FP16_VECTOR_FLAG] = '1'
        self.assertTrue(self.adapter.patch_functional(self.module))
        self.assertFalse(self.adapter.patch_functional(self.module))
        replacement = self.module.logprobs_from_logits_v2
        os.environ[self.adapter.FP16_VECTOR_FLAG] = '0'
        with self.assertRaises(self.Unsupported): self.adapter.patch_functional(self.module)
        self.assertIs(self.module.logprobs_from_logits_v2, replacement)

    def test_runtime_defaults_code_and_exceptiontable_guards_are_exact(self):
        os.environ[self.adapter.FLAG] = '1'
        fn = self.module.logprobs_from_logits_v2; fn.__defaults__ = (True,)
        with self.assertRaises(self.Unsupported): self.adapter.patch_functional(self.module)
        self.module = self.make_module(); fn = self.module.logprobs_from_logits_v2
        fn.__code__ = (lambda logits, labels: None).__code__
        with self.assertRaises(self.Unsupported): self.adapter.patch_functional(self.module)
        self.module = self.make_module(); fn = self.module.logprobs_from_logits_v2
        if hasattr(fn.__code__, 'co_exceptiontable'):
            fn.__code__ = fn.__code__.replace(co_exceptiontable=b'\x01')
            with self.assertRaises(self.Unsupported): self.adapter.patch_functional(self.module)

    def test_owned_idempotency_public_transaction_rollback_and_external_alias_protection(self):
        os.environ[self.adapter.FLAG] = '1'; original = self.module.logprobs_from_logits_v2
        self.assertTrue(self.adapter.patch_functional(self.module)); self.assertFalse(self.adapter.patch_functional(self.module))
        self.assertIs(self.alias.logprobs_from_logits_v2, self.module.logprobs_from_logits_v2)
        for handle in reversed(self.handles): self.assertTrue(self.patcher.restore_method(handle))
        self.assertIs(self.module.logprobs_from_logits_v2, original)
        self.assertIs(self.alias.logprobs_from_logits_v2, original)
        self.assertTrue(self.adapter.patch_functional(self.module))
        external = lambda *args: None; self.module.logprobs_from_logits_v2 = external
        with self.assertRaises(self.Unsupported): self.adapter.patch_functional(self.module)
        self.assertIs(self.module.logprobs_from_logits_v2, external)


if __name__ == '__main__':
    unittest.main()
