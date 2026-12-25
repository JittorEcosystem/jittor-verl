"""HOST-only ownership controls: stand-in public registrars, no framework math.

The two original source strings are fixed public4102/TF58a source fixtures.
They define functions but never call tensor operations. Run on58 only.
"""
from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest

_TF_SOURCE = '"""Private Transformers operator replacements, installed with rollback."""\nfrom ._common import UnsupportedAdapterVersion, replace, require_version, required_patch\n\n\ndef grouped_mm(input, weight, offsets, *args, **kwargs):\n    from .adapter import SUPPORTED_VERSIONS\n    require_version("transformers", SUPPORTED_VERSIONS)\n    import torch\n    output = torch.zeros((input.shape[0], weight.shape[2]),\n                         dtype=input.dtype, device=input.device)\n    start = 0\n    for index, end in enumerate(offsets.tolist()):\n        end = int(end)\n        if end > start:\n            output[start:end] = torch.matmul(input[start:end], weight[index])\n        start = end\n    return output\n\n\n@required_patch\ndef patch_custom_ops(module):\n    original = vars(module).get("_CUSTOM_OP_OVERRIDES")\n    if not isinstance(original, dict):\n        raise UnsupportedAdapterVersion("Jittor integration operator registry changed")\n    name = "transformers::grouped_mm_fallback"\n    previous = original.get(name)\n    if previous is grouped_mm:\n        return False\n    if previous is not None:\n        raise UnsupportedAdapterVersion("Transformers grouped matmul has another owner")\n    replace(module, "_CUSTOM_OP_OVERRIDES", {**original, name: grouped_mm}, original)\n    return True\n\n\ndef register(register_module_patch):\n    register_module_patch("jittor.compat.integrations", patch_custom_ops)\n'
_CORE_FUNCTION_SOURCE = 'def _transformers_grouped_mm_fallback(input, weight, offsets, *args, **kwargs):\n    """Grouped matmul over row ranges delimited by `offsets`.\n\n    transformers registers this op as a fallback for a fused CUDA kernel that\n    Jittor does not provide; its own body is written against torch primitives\n    that do not survive the shim, so the adaptation is done here.\n    """\n    import jittor as jt\n\n    output = jt.zeros((input.shape[0], weight.shape[2]), dtype=input.dtype)\n    values = offsets.numpy().tolist() if hasattr(offsets, "numpy") else list(offsets)\n    start = 0\n    for index, end in enumerate(values):\n        end = int(end)\n        if end > start:\n            output[start:end] = jt.matmul(input[start:end], weight[index])\n        start = end\n    return output\n'
_TF_SHA = '0b8b92926126ced26968773e32feb6f896e84f897d681ebec257e6af1ff54600'
_CORE_SHA = '04c7de56fb4f415076fa9111681d8ff1b9ed3a9bf1d6855214983d01286f6d1d'
_KEYS = ('jittor_verl', 'jittor_verl._common', 'jittor_verl.transformers_registration',
         'jittor', 'jittor.compat', 'jittor.compat.module_patcher',
         'jittor.compat.integrations', 'jittor_transformers',
         'jittor_transformers._common', 'jittor_transformers.custom_ops')


class TestTransformersRegistration(unittest.TestCase):
    def setUp(self):
        self.saved = {name: sys.modules[name] for name in _KEYS if name in sys.modules}
        self.tmp = tempfile.TemporaryDirectory(prefix='verl-TF-registration-')
        self.root = Path(self.tmp.name)
        self.callbacks, self.calls, self.transactions = {}, [], []
        for name in ('jittor_verl', 'jittor', 'jittor.compat', 'jittor_transformers'):
            module = types.ModuleType(name)
            module.__path__ = []
            sys.modules[name] = module
        common = types.ModuleType('jittor_verl._common')
        class UnsupportedAdapterVersion(ImportError):
            pass
        self.Unsupported = UnsupportedAdapterVersion
        common.UnsupportedAdapterVersion = UnsupportedAdapterVersion
        def required_patch(callback):
            callback._jittor_required_patch = True
            return callback
        common.required_patch = required_patch
        sys.modules[common.__name__] = common
        public = types.ModuleType('jittor.compat.module_patcher')
        def register_module_patch(path, callback):
            row = self.callbacks.setdefault(path, [])
            if not any(value is callback for value in row):
                row.append(callback)
            return callback
        def patch_method(owner, name, replacement, expected):
            if getattr(owner, name) is not expected:
                raise RuntimeError('public expected-owner conflict')
            record = (owner, name, expected, replacement)
            self.calls.append(record)
            if self.transactions:
                self.transactions[-1].append(record)
            setattr(owner, name, replacement)
            return record
        public.register_module_patch = register_module_patch
        public.patch_method = patch_method
        sys.modules[public.__name__] = public
        self.public = public
        tfcommon = types.ModuleType('jittor_transformers._common')
        tfcommon.UnsupportedAdapterVersion = UnsupportedAdapterVersion
        tfcommon.required_patch = required_patch
        tfcommon.require_version = lambda *args, **kwargs: None
        tfcommon.replace = lambda owner, name, value, expected: patch_method(owner, name, value, expected)
        sys.modules[tfcommon.__name__] = tfcommon
        self.tf_file = self.root / 'custom_ops.py'
        self.tf_file.write_text(_TF_SOURCE)
        self.tf = self.source_module('jittor_transformers.custom_ops', self.tf_file)
        self.core_file = self.root / 'integrations.py'
        self.core_file.write_text(_CORE_FUNCTION_SOURCE)
        self.core = self.source_module('jittor.compat.integrations', self.core_file)
        self.canonical = self.core._transformers_grouped_mm_fallback
        self.target = self.tf.grouped_mm
        self.other = object()
        self.core._CUSTOM_OP_OVERRIDES = {
            'transformers::grouped_mm_fallback': self.canonical,
            'other::existing': self.other}
        self.original_registry = self.core._CUSTOM_OP_OVERRIDES
        here = Path(__file__).resolve().parent.parent
        paths = [here / 'jittor_verl/transformers_registration.py',
                 here / 'product/jittor_verl/transformers_registration.py']
        product = next(path for path in paths if path.is_file())
        self.product = self.source_module('jittor_verl.transformers_registration', product)

    def source_module(self, name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        exec(compile(path.read_text(), str(path), 'exec'), vars(module))
        return module

    def tearDown(self):
        for name in _KEYS:
            sys.modules.pop(name, None)
        sys.modules.update(self.saved)
        self.tmp.cleanup()

    @contextmanager
    def public_transaction(self):
        records = []
        self.transactions.append(records)
        try:
            yield records
        except BaseException:
            # Models the documented conflict-aware public transaction rollback.
            for owner, name, previous, replacement in reversed(records):
                if getattr(owner, name) is replacement:
                    setattr(owner, name, previous)
            raise
        finally:
            self.transactions.pop()

    def assert_unchanged_after_rejection(self):
        before = self.core._CUSTOM_OP_OVERRIDES
        with self.assertRaises(self.Unsupported):
            self.product.bridge_custom_ops(self.core)
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES, before)
        self.assertEqual(self.calls, [])

    def test_fixed_public_source_fingerprints(self):
        self.assertEqual(hashlib.sha256(_TF_SOURCE.encode()).hexdigest(), _TF_SHA)
        self.assertEqual(hashlib.sha256(_CORE_FUNCTION_SOURCE.encode()).hexdigest(), _CORE_SHA)

    def test_register_before_public_TF_and_idempotent(self):
        self.product.register()
        self.product.register()
        self.assertEqual(self.callbacks, {'jittor.compat.integrations': [self.product.bridge_custom_ops]})
        self.assertTrue(self.product.bridge_custom_ops._jittor_required_patch)
        self.tf.register(self.public.register_module_patch)
        self.assertEqual(self.callbacks['jittor.compat.integrations'],
                         [self.product.bridge_custom_ops, self.tf.patch_custom_ops])

    def test_transfers_same_public_object_then_original_TF_callback_skips(self):
        self.assertTrue(self.product.bridge_custom_ops(self.core))
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES['transformers::grouped_mm_fallback'], self.target)
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES['other::existing'], self.other)
        self.assertIs(self.core._transformers_grouped_mm_fallback, self.canonical)
        self.assertFalse(self.tf.patch_custom_ops(self.core))
        self.assertFalse(self.product.bridge_custom_ops(self.core))
        self.assertEqual(len(self.calls), 1)
        owner, name, previous, replacement = self.calls[0]
        self.assertIs(owner, self.core)
        self.assertEqual(name, '_CUSTOM_OP_OVERRIDES')
        self.assertIs(previous, self.original_registry)
        self.assertIs(replacement, self.core._CUSTOM_OP_OVERRIDES)

    def test_public_registrar_with_core_owner_guard(self):
        guard = (
            "    # Published 2.0-refactor still owns this implementation. Do not replace\n"
            "    # it merely because newer, unpublished cores moved ownership here.\n"
            '    core_owner = vars(module).get("_transformers_grouped_mm_fallback")\n'
            "    if callable(core_owner) and previous is core_owner:\n"
            "        return False\n"
        )
        anchor = "    if previous is not None:"
        self.tf_file.write_text(_TF_SOURCE.replace(anchor, guard + anchor))
        updated = self.source_module('jittor_transformers.custom_ops', self.tf_file)
        self.assertFalse(updated.patch_custom_ops(self.core))
        self.assertTrue(self.product.bridge_custom_ops(self.core))
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES['transformers::grouped_mm_fallback'],
                      updated.grouped_mm)
        self.assertFalse(updated.patch_custom_ops(self.core))

    def test_unknown_registration_owner_rejected(self):
        self.core._CUSTOM_OP_OVERRIDES['transformers::grouped_mm_fallback'] = lambda *args: None
        self.assert_unchanged_after_rejection()

    def test_missing_registration_not_silently_created(self):
        self.core._CUSTOM_OP_OVERRIDES.pop('transformers::grouped_mm_fallback')
        self.assert_unchanged_after_rejection()

    def test_wrong_registry_type_rejected(self):
        self.core._CUSTOM_OP_OVERRIDES = []
        self.assert_unchanged_after_rejection()

    def test_offs_core_checks_positional_and_keyword_defaults(self):
        # Use a small source fixture for registration, never for computation.
        source = ("def _transformers_grouped_mm_fallback(input, weight, offs=None, *, offsets=None):\n"
                  "    return offs if offs is not None else offsets\n")
        self.core_file.write_text(source)
        core = self.source_module('jittor.compat.integrations', self.core_file)
        function = core._transformers_grouped_mm_fallback
        core._CUSTOM_OP_OVERRIDES = {self.product._OPERATOR: function}
        self.product._CORE_OFFS_SHA = hashlib.sha256(source.encode()).hexdigest()
        self.assertTrue(self.product.bridge_custom_ops(core))
        self.assertFalse(self.product.bridge_custom_ops(core))
        for defaults, keywords in (((1,), {'offsets': None}), ((None,), {'offsets': 1}),
                                   (None, None), ((None,), {'wrong': None})):
            function.__defaults__, function.__kwdefaults__ = defaults, keywords
            with self.assertRaises(self.product.UnsupportedAdapterVersion):
                self.product.bridge_custom_ops(core)

    def test_placement_owner_guards_and_defaults(self):
        source = ("def _transformers_grouped_mm_fallback(input, weight, offs=None, *, offsets=None):\n"
                  "    return input, weight, offs, offsets\n")
        self.core_file.write_text(source)
        core = self.source_module('jittor.compat.integrations', self.core_file)
        fn = core._transformers_grouped_mm_fallback
        core._CUSTOM_OP_OVERRIDES = {self.product._OPERATOR: fn}
        with self.assertRaises(self.product.UnsupportedAdapterVersion):
            self.product.bridge_custom_ops(core)
        self.product._CORE_PLACEMENT_SHA = hashlib.sha256(source.encode()).hexdigest()
        self.assertTrue(self.product.bridge_custom_ops(core))
        self.assertFalse(self.product.bridge_custom_ops(core))
        fn.__kwdefaults__ = {'offsets': 1}
        with self.assertRaises(self.product.UnsupportedAdapterVersion):
            self.product.bridge_custom_ops(core)

    def test_canonical_runtime_code_replacement_rejected(self):
        self.canonical.__code__ = (lambda *args, **kwargs: 'changed').__code__
        self.assert_unchanged_after_rejection()

    def test_canonical_defaults_replacement_rejected(self):
        self.canonical.__defaults__ = (1,)
        self.assert_unchanged_after_rejection()

    def test_canonical_keyword_defaults_rejected(self):
        self.canonical.__kwdefaults__ = {'unexpected': 1}
        self.assert_unchanged_after_rejection()

    def test_canonical_closure_rejected(self):
        captured = object()
        def closure(*args, **kwargs):
            return captured
        function = types.FunctionType(closure.__code__, vars(self.core),
                                      self.canonical.__name__, closure=closure.__closure__)
        function.__qualname__ = self.canonical.__qualname__
        self.core._transformers_grouped_mm_fallback = function
        self.core._CUSTOM_OP_OVERRIDES['transformers::grouped_mm_fallback'] = function
        self.assert_unchanged_after_rejection()

    def test_canonical_foreign_globals_rejected(self):
        foreign = types.FunctionType(self.canonical.__code__, dict(vars(self.core)),
                                     self.canonical.__name__)
        self.core._transformers_grouped_mm_fallback = foreign
        self.core._CUSTOM_OP_OVERRIDES['transformers::grouped_mm_fallback'] = foreign
        self.assert_unchanged_after_rejection()

    def test_canonical_source_change_rejected(self):
        self.core_file.write_text(_CORE_FUNCTION_SOURCE.replace('start = 0', 'start = 1'))
        self.assert_unchanged_after_rejection()

    def test_TF_full_file_change_rejected(self):
        self.tf_file.write_text(_TF_SOURCE + '\n# changed file\n')
        self.assert_unchanged_after_rejection()

    def test_TF_runtime_code_replacement_rejected(self):
        self.target.__code__ = (lambda *args, **kwargs: None).__code__
        self.assert_unchanged_after_rejection()

    def test_TF_runtime_defaults_rejected(self):
        self.target.__defaults__ = (None,)
        self.assert_unchanged_after_rejection()

    def test_unknown_core_module_identity_rejected(self):
        sys.modules[self.core.__name__] = types.ModuleType(self.core.__name__)
        self.assert_unchanged_after_rejection()

    def test_unknown_TF_module_identity_rejected(self):
        self.tf.__name__ = 'foreign.custom_ops'
        self.assert_unchanged_after_rejection()

    def test_normal_transaction_rollback_restores_original_registry(self):
        with self.assertRaisesRegex(RuntimeError, 'later required hook failed'):
            with self.public_transaction():
                self.product.bridge_custom_ops(self.core)
                raise RuntimeError('later required hook failed')
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES, self.original_registry)
        self.assertTrue(self.product.bridge_custom_ops(self.core))

    def test_external_replacement_after_patch_is_never_overwritten_on_rollback(self):
        foreign = {'transformers::grouped_mm_fallback': object()}
        with self.assertRaisesRegex(RuntimeError, 'rollback'):
            with self.public_transaction():
                self.product.bridge_custom_ops(self.core)
                self.core._CUSTOM_OP_OVERRIDES = foreign
                raise RuntimeError('rollback')
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES, foreign)
        with self.assertRaises(self.Unsupported):
            self.product.bridge_custom_ops(self.core)
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES, foreign)
        self.assertEqual(len(self.calls), 1)

    def test_external_race_expected_owner_guard_preserved(self):
        foreign = {'transformers::grouped_mm_fallback': object()}
        original_patch = self.public.patch_method
        def conflict(owner, name, replacement, expected):
            setattr(owner, name, foreign)
            return original_patch(owner, name, replacement, expected)
        self.public.patch_method = conflict
        with self.assertRaisesRegex(RuntimeError, 'expected-owner conflict'):
            self.product.bridge_custom_ops(self.core)
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES, foreign)
        self.assertEqual(self.calls, [])

    def test_repeat_still_checks_canonical_runtime_integrity(self):
        self.product.bridge_custom_ops(self.core)
        self.canonical.__code__ = (lambda *args, **kwargs: None).__code__
        with self.assertRaises(self.Unsupported):
            self.product.bridge_custom_ops(self.core)
        self.assertIs(self.core._CUSTOM_OP_OVERRIDES['transformers::grouped_mm_fallback'], self.target)
        self.assertEqual(len(self.calls), 1)


if __name__ == '__main__':
    unittest.main()
