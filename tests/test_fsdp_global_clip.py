"""HOST metadata/call contracts only; no framework or numerical execution."""
import ast
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest


def _code_contract(code):
    return (code.co_code, tuple(_code_contract(x) if isinstance(x, types.CodeType) else x
                              for x in code.co_consts), code.co_names, code.co_varnames,
            code.co_freevars, code.co_cellvars, code.co_argcount, code.co_kwonlyargcount,
            getattr(code, 'co_posonlyargcount', 0), code.co_flags,
            getattr(code, 'co_exceptiontable', b''))


class TestFSDPGlobalClip(unittest.TestCase):
    def setUp(self):
        self.modules = dict(sys.modules)
        self.environment = dict(os.environ)
        self.tmp = tempfile.TemporaryDirectory(prefix='HOST-fsdp-global-clip-')
        self.directory = Path(self.tmp.name)
        self.calls, self.changes = [], []
        here = Path(__file__).resolve().parent
        product = next(p for p in (here.parent/'jittor_verl', here.parent/'product/jittor_verl')
                       if (p/'fsdp_global_clip.py').is_file())
        package = types.ModuleType('jittor_verl'); package.__path__ = []
        sys.modules[package.__name__] = package
        common = types.ModuleType('jittor_verl._common')
        class Unsupported(ImportError): pass
        self.Unsupported = common.UnsupportedAdapterVersion = Unsupported
        def version(name, accepted):
            if getattr(sys.modules[name], '__version__', None) not in accepted:
                raise Unsupported('unsupported original version')
        def replace(owner, name, replacement, expected):
            if getattr(owner, name) is not expected:
                raise Unsupported('external owner')
            self.changes.append((owner, name, expected, replacement))
            setattr(owner, name, replacement)
        common.require_version = version
        common.required_patch = lambda function: function
        common.replace = replace
        common.replace_bound_aliases = lambda *args: None
        sys.modules[common.__name__] = common
        contract = types.ModuleType('jittor_verl.jagged_loss_mask')
        contract._code_contract = _code_contract; sys.modules[contract.__name__] = contract
        spec = importlib.util.spec_from_file_location('jittor_verl.fsdp_global_clip', product/'fsdp_global_clip.py')
        self.adapter = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.adapter; spec.loader.exec_module(self.adapter)
        os.environ.pop(self.adapter.FLAG, None)
        root = types.ModuleType('verl'); root.__version__ = '0.9.1'; sys.modules['verl'] = root
        self.torch = types.ModuleType('torch')
        class Tensor: pass
        self.torch.Tensor = Tensor
        self.torch.compat_report_torch_api_version = lambda: 'HOST-metadata-only'
        self.torch.device = lambda text: types.SimpleNamespace(type=text.split(':')[0])
        self.result = object()
        def clip(*args, **kwargs):
            self.calls.append(('public', args, kwargs)); return self.result
        self.torch.nn = types.SimpleNamespace(utils=types.SimpleNamespace(clip_grad_norm_=clip))
        sys.modules['torch'] = self.torch
        filename = self.directory/'fsdp_utils.py'
        shutil.copyfile(here/'fixtures/verl_fsdp_utils.original.txt', filename)
        module = types.ModuleType(self.adapter.MODULE); module.__file__ = str(filename)
        module.torch = self.torch
        code = self.adapter._original_code(filename.read_bytes(), str(filename))
        module.fsdp2_clip_grad_norm_ = types.FunctionType(code, vars(module), self.adapter.FUNCTION,
                                                         argdefs=(2.0, False, None))
        sys.modules[module.__name__] = module; self.module = module

    def tearDown(self):
        for owner, name, original, replacement in reversed(self.changes):
            if getattr(owner, name) is replacement: setattr(owner, name, original)
        for name in tuple(sys.modules):
            if name not in self.modules: del sys.modules[name]
        sys.modules.update(self.modules)
        os.environ.clear(); os.environ.update(self.environment)
        self.tmp.cleanup()

    def parameter(self, device):
        value = self.torch.Tensor(); value.device = device; return value

    def test_default_off_invalid_and_registration(self):
        callbacks = []
        self.adapter.register(lambda *args: callbacks.append(args))
        self.assertEqual(callbacks, [])
        os.environ[self.adapter.FLAG] = 'invalid'
        with self.assertRaises(self.Unsupported): self.adapter.enabled()
        os.environ[self.adapter.FLAG] = '1'
        self.adapter.register(lambda *args: callbacks.append(args))
        self.assertEqual([x[0] for x in callbacks], [self.adapter.MODULE, 'verl'])

    def test_cuda_delegate_keeps_arguments_return_and_one_generator_consumption(self):
        os.environ[self.adapter.FLAG] = '1'
        self.assertTrue(self.adapter.patch_module(self.module))
        params = [self.parameter('cuda:0'), self.parameter('cuda:0')]
        result = self.module.fsdp2_clip_grad_norm_((x for x in params), 0.25, 1.0, True, False)
        self.assertIs(result, self.result)
        self.assertEqual(self.calls, [('public', (params, 0.25), dict(
            norm_type=1.0, error_if_nonfinite=True, foreach=False))])

    def test_cpu_empty_and_mixed_delegate_original_once(self):
        for params in ([], [self.parameter('cpu')],
                       [self.parameter('cuda:0'), self.parameter('cpu')]):
            calls = []
            def original(*args): calls.append(args); return self.result
            wrapper = self.adapter._wrap(original, self.torch)
            self.assertIs(wrapper(iter(params), 3.0, 4.0, True, None), self.result)
            self.assertEqual(calls, [(params, 3.0, 4.0, True, None)])
        self.assertEqual(self.calls, [])

    def test_native_torch_cuda_without_public_compat_capability_keeps_original(self):
        del self.torch.compat_report_torch_api_version
        params, calls = [self.parameter('cuda:0')], []
        def original(*args): calls.append(args); return self.result
        wrapper = self.adapter._wrap(original, self.torch)
        self.assertIs(wrapper(iter(params), 3.0, 4.0, True, None), self.result)
        self.assertEqual(calls, [(params, 3.0, 4.0, True, None)])
        self.assertEqual(self.calls, [])

    def test_owned_idempotency_foreign_owner_and_default_tamper(self):
        os.environ[self.adapter.FLAG] = '1'
        self.assertTrue(self.adapter.patch_module(self.module))
        self.assertFalse(self.adapter.patch_module(self.module))
        replacement = self.module.fsdp2_clip_grad_norm_
        replacement.__defaults__ = (2, False, None)
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(self.module)
        self.module.fsdp2_clip_grad_norm_ = lambda *args: None
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(self.module)

    def test_source_and_version_reject_before_mutation(self):
        os.environ[self.adapter.FLAG] = '1'
        sys.modules['verl'].__version__ = '0.9.2'
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(self.module)
        sys.modules['verl'].__version__ = '0.9.1'
        filename = Path(self.module.__file__); filename.write_bytes(filename.read_bytes()+b'\n# altered\n')
        with self.assertRaises(self.Unsupported): self.adapter.patch_module(self.module)
        self.assertEqual(self.changes, [])

    def test_partial_root_defers_without_seeding_version(self):
        os.environ[self.adapter.FLAG] = '1'
        del sys.modules['verl'].__version__
        self.assertFalse(self.adapter.patch_deferred(self.module))
        self.assertEqual(self.changes, [])
        sys.modules['verl'].__version__ = '0.9.1'
        self.assertTrue(self.adapter.patch_root(sys.modules['verl']))


    def diagnostic(self):
        # Real pinned function code and complete source files, without executing
        # third-party imports or a framework. This checks actual install wiring.
        here = Path(__file__).resolve().parent
        engine_name = 'verl.workers.engine.fsdp.transformer_impl'
        filename = self.directory/'transformer_impl.py'
        shutil.copyfile(here/'fixtures/verl_fsdp_transformer_impl.original.txt', filename)
        engine = types.ModuleType(engine_name); engine.__file__ = str(filename)
        compiled = compile(filename.read_bytes(), str(filename), 'exec', dont_inherit=True)
        def method(class_name, method_name):
            owner = next(x for x in compiled.co_consts
                         if isinstance(x, types.CodeType) and x.co_name == class_name)
            code = next(x for x in owner.co_consts
                        if isinstance(x, types.CodeType) and x.co_name == method_name)
            return types.FunctionType(code, vars(engine))
        engine.FSDPEngine = type('FSDPEngine', (), dict(optimizer_step=method('FSDPEngine', 'optimizer_step')))
        engine.FSDPEngineWithLMHead = type('FSDPEngineWithLMHead', (), dict(forward_step=method('FSDPEngineWithLMHead', 'forward_step')))
        engine.fsdp2_clip_grad_norm_ = self.module.fsdp2_clip_grad_norm_
        sys.modules[engine_name] = engine
        product = here.parent/'tools/reproduction/grpo_diagnostics.py'
        spec = importlib.util.spec_from_file_location('HOST_real_grpo_diagnostics', product)
        diag = importlib.util.module_from_spec(spec); spec.loader.exec_module(diag)
        os.environ['VERL_REPRO_DIAGNOSTICS'] = '1'
        os.environ.pop('VERL_REPRO_STACK_INTERVAL', None)
        return diag, engine

    def test_diagnostic_flag_off_retains_pinned_original_clip(self):
        original = self.module.fsdp2_clip_grad_norm_
        diag, engine = self.diagnostic(); diag.install()
        self.assertIs(engine.fsdp2_clip_grad_norm_.__wrapped__, original)

    def test_diagnostic_composes_actual_verified_public_clip_delegate(self):
        os.environ[self.adapter.FLAG] = '1'
        self.adapter.patch_module(self.module)
        delegate = self.module.fsdp2_clip_grad_norm_
        diag, engine = self.diagnostic(); diag.install()
        self.assertIs(engine.fsdp2_clip_grad_norm_.__wrapped__, delegate)
        events = []
        diag.emit = lambda stage, record: events.append(stage)
        diag.summarize = lambda parameters: {'HOST_parameters': len(parameters)}
        params = [self.parameter('cuda:0')]
        self.assertIs(engine.fsdp2_clip_grad_norm_(iter(params), .25), self.result)
        self.assertEqual([row[0] for row in self.calls], ['public'])
        self.assertEqual(events, ['before_original_clip', 'after_clip'])

    def test_diagnostic_rejects_mismatched_bound_alias_before_mutation(self):
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(self.module)
        diag, engine = self.diagnostic(); before = engine.FSDPEngine.optimizer_step
        engine.fsdp2_clip_grad_norm_ = lambda *args: None
        with self.assertRaisesRegex(RuntimeError, 'alias differs'): diag.install()
        self.assertIs(engine.FSDPEngine.optimizer_step, before)

    def test_diagnostic_rejects_changed_pinned_source_before_mutation(self):
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(self.module)
        diag, engine = self.diagnostic(); before = engine.FSDPEngine.optimizer_step
        path = Path(self.module.__file__); path.write_bytes(path.read_bytes()+b'\n# changed source\n')
        with self.assertRaisesRegex(RuntimeError, 'source differs'): diag.install()
        self.assertIs(engine.FSDPEngine.optimizer_step, before)

    def test_diagnostic_rejects_fake_wrapped_clip_delegate(self):
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(self.module)
        legitimate = self.module.fsdp2_clip_grad_norm_
        def foreign(*args, **kwargs): return None
        foreign.__wrapped__ = legitimate.__wrapped__
        self.module.fsdp2_clip_grad_norm_ = foreign
        diag, engine = self.diagnostic(); before = engine.FSDPEngine.optimizer_step
        with self.assertRaises(self.Unsupported): diag.install()
        self.assertIs(engine.FSDPEngine.optimizer_step, before)



    def test_diagnostic_rejects_invalid_optin(self):
        diag, engine = self.diagnostic(); os.environ[self.adapter.FLAG] = 'invalid'
        with self.assertRaises(self.Unsupported): diag.install()

    def test_diagnostic_rejects_wrapped_original_runtime_tamper(self):
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(self.module)
        original = self.module.fsdp2_clip_grad_norm_.__wrapped__
        original.__code__ = original.__code__.replace(co_consts=original.__code__.co_consts+('HOST-runtime-tamper',))
        diag, engine = self.diagnostic()
        with self.assertRaisesRegex(RuntimeError, 'original runtime differs'): diag.install()

    def test_diagnostic_revalidates_owned_runtime_defaults_and_closure(self):
        os.environ[self.adapter.FLAG] = '1'; self.adapter.patch_module(self.module)
        current = self.module.fsdp2_clip_grad_norm_
        diag, engine = self.diagnostic()
        defaults = current.__defaults__
        current.__defaults__ = (2, False, None)
        with self.assertRaises(self.Unsupported): diag.install()
        current.__defaults__ = defaults
        code = current.__code__; current.__code__ = code.replace(co_name='tampered_wrapper')
        with self.assertRaises(self.Unsupported): diag.install()
        current.__code__ = code
        cell = next(cell for cell in current.__closure__ if cell.cell_contents is current.__wrapped__)
        original = cell.cell_contents; cell.cell_contents = lambda *args: None
        with self.assertRaises(self.Unsupported): diag.install()
        cell.cell_contents = original


if __name__ == '__main__':
    unittest.main()
