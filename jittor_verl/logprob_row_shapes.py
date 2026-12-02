"""Private verl FP32/FP64 row-reduction shape normalization, default off.

Keep the original gather, individual logsumexp operations and subtraction. Only
prove and remove the extra terminal singleton produced by native scalar rows.
No public gather/reduction/Tensor API is changed. A separate default-off
FP16-only policy batches the same log_softmax/gather formula to avoid row slices.
"""
import ast
from functools import update_wrapper
import hashlib
import inspect
from importlib.machinery import ModuleSpec
import os
from pathlib import Path
import sys
import types
import weakref

from ._common import require_version, required_patch, replace, replace_bound_aliases, UnsupportedAdapterVersion
from .jagged_loss_mask import _code_contract

ROOT = 'verl'
ROOT_SHA256 = '513270d0f054e18b66dce36220d001df3030c94b6967864ad3824fbd9d742285'
MODULE = 'verl.utils.torch_functional'
MODULE_SHA256 = '9855e101c19b64c90d1f07bf47ce3e628751afe979b40d2b863ae6d16aa4cee1'
FUNCTION = 'logprobs_from_logits_v2'
FUNCTION_SHA256 = '1074be97faf338ae07d3c2351db0752714541a17e0616a785ee65b6fc14ea262'
FLAG = 'JITTOR_VERL_LOGPROB_ROW_SHAPES'
FP16_VECTOR_FLAG = 'JITTOR_VERL_LOGPROB_FP16_VECTOR'
_STACK = 'torch.stack([torch.logsumexp(logit, dim=-1) for logit in logits])'
_RECORDS = weakref.WeakKeyDictionary()


def enabled():
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    return value == '1'


def fp16_vector_enabled():
    value = os.environ.get(FP16_VECTOR_FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FP16_VECTOR_FLAG + ' must be absent, 0 or 1')
    return value == '1'


def _normalize_row_reduction(values, labels):
    expected, actual = tuple(labels.shape), tuple(values.shape)
    if actual == expected:
        return values
    # Only N independent scalar reductions, physically stored as [N,1].
    # Never flatten a final broadcasted [N,N] or arbitrary equal-numel tensor.
    if (labels.dim() != 1 or values.dim() != 2 or actual != expected + (1,)
            or values.device != labels.device):
        raise ValueError('private verl row reductions differ from exact label geometry')
    result = values.reshape(expected)
    if tuple(result.shape) != expected or result.dtype != values.dtype or result.device != values.device:
        raise ValueError('private verl row normalization changed dtype, device or label shape')
    return result


def _original_code(source, filename):
    code = compile(source, filename, 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    return next(value for value in code.co_consts if isinstance(value, types.CodeType) and value.co_name == FUNCTION)


def _prepare(original, source, filename, vector_fp16=False):
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == FUNCTION)
    if function.decorator_list or len(function.body) != 3 or not isinstance(function.body[1], ast.If):
        raise UnsupportedAdapterVersion('original verl row-reduction branch changed')
    branch = function.body[1]
    expected_test = ast.parse('logits.dtype in [torch.float32, torch.float64]', mode='eval').body
    if ast.dump(branch.test) != ast.dump(expected_test):
        raise UnsupportedAdapterVersion('original verl FP32/FP64 branch changed')
    expected = ast.dump(ast.parse(_STACK, mode='eval').body)
    matches = [node for node in branch.body if isinstance(node, ast.Assign)
               and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == 'logsumexp_values' and ast.dump(node.value) == expected]
    if len(matches) != 1:
        raise UnsupportedAdapterVersion('original verl row-stack expression count changed')
    assignment = matches[0]
    assignment.value = ast.copy_location(ast.Call(
        func=ast.Name(id='_jittor_normalize_rows', ctx=ast.Load()),
        args=[assignment.value, ast.Name(id='labels', ctx=ast.Load())], keywords=[]), assignment.value)
    if vector_fp16:
        # Same FP16 formula as pinned logprobs_from_logits_naive. Do not widen
        # logits, alter autocast, or change the original BF16 row-wise branch.
        # NPU log_softmax may return FP32, while the FP16 route publishes
        # FP16 label scores. Convert only the gathered scores.
        fp16_branch = ast.parse('''if logits.dtype == torch.float16:
    row_logprobs = F.log_softmax(logits, dim=-1)
    logprobs_labels = row_logprobs.gather(dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    logprobs_labels = logprobs_labels.to(dtype=logits.dtype)
''').body[0]
        ast.increment_lineno(fp16_branch, branch.orelse[0].lineno - fp16_branch.lineno)
        fp16_branch.orelse = branch.orelse
        branch.orelse = [fp16_branch]
    function.returns = None
    for argument in list(function.args.posonlyargs) + function.args.args + function.args.kwonlyargs:
        argument.annotation = None
    factory = ast.parse('def _make(_jittor_normalize_rows):\n    pass\n')
    factory.body[0].body = [function, ast.Return(ast.Name(id=FUNCTION, ctx=ast.Load()))]
    ast.fix_missing_locations(factory)
    namespace = {}
    exec(compile(factory, filename, 'exec', dont_inherit=True), original.__globals__, namespace)
    replacement = namespace['_make'](_normalize_row_reduction)
    update_wrapper(replacement, original)
    replacement.__defaults__, replacement.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    return replacement


@required_patch
def patch_functional(module):
    if not enabled():
        return False
    require_version('verl', frozenset(('0.9.1',)))
    if module.__name__ != MODULE:
        raise UnsupportedAdapterVersion('unknown verl row-shape module')
    source = Path(module.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != MODULE_SHA256:
        raise UnsupportedAdapterVersion('original verl row-shape source changed')
    original = vars(module).get(FUNCTION)
    vector_fp16 = fp16_vector_enabled()
    previous = _RECORDS.get(module)
    if previous is not None:
        old, replacement, contract, installed_vector_fp16 = previous
        if original is replacement:
            if vector_fp16 != installed_vector_fp16:
                raise UnsupportedAdapterVersion("owned verl FP16 vector policy changed after installation")
            if (_code_contract(original.__code__) != contract or original.__globals__ is not vars(module)
                    or original.__defaults__ is not None or original.__kwdefaults__ is not None
                    or original.__closure__ is None
                    or tuple(cell.cell_contents for cell in original.__closure__) != (_normalize_row_reduction,)):
                raise UnsupportedAdapterVersion('owned verl row-shape consumer changed')
            return False
        if original is not old:
            raise UnsupportedAdapterVersion('external verl row-shape owner must not be overwritten')
    if (not isinstance(original, types.FunctionType) or original.__globals__ is not vars(module)
            or original.__module__ != MODULE or original.__qualname__ != FUNCTION
            or original.__closure__ is not None or hasattr(original, '__wrapped__')
            or original.__defaults__ is not None or original.__kwdefaults__ is not None
            or hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != FUNCTION_SHA256
            or _code_contract(original.__code__) != _code_contract(_original_code(source, module.__file__))):
        raise UnsupportedAdapterVersion('original verl row-shape runtime or owner changed')
    replacement = _prepare(original, source, module.__file__, vector_fp16=vector_fp16)
    replace(module, FUNCTION, replacement, original)
    replace_bound_aliases('verl', FUNCTION, original, replacement)
    _RECORDS[module] = (original, replacement, _code_contract(replacement.__code__), vector_fp16)
    return True


@required_patch
def patch_root(root):
    """Run after the genuine package body, never from a partial child import."""
    if not enabled():
        return False
    if (not isinstance(root, types.ModuleType) or root.__name__ != ROOT
            or sys.modules.get(ROOT) is not root or root.__package__ != ROOT):
        raise UnsupportedAdapterVersion('unknown canonical verl root for row shapes')
    # The public import loader calls this after exec_module: __version__ is
    # assigned, even though importlib may still mark root spec initializing.
    require_version(ROOT, frozenset(('0.9.1',)))
    filename = Path(root.__file__).resolve()
    spec = root.__spec__
    if (filename.name != '__init__.py' or not isinstance(spec, ModuleSpec)
            or spec.name != ROOT or spec.origin is None
            or Path(spec.origin).resolve() != filename
            or root.__loader__ is not spec.loader
            or not callable(getattr(spec.loader, 'exec_module', None))
            or hashlib.sha256(filename.read_bytes()).hexdigest() != ROOT_SHA256):
        raise UnsupportedAdapterVersion('original verl root source or loader changed')
    functional = sys.modules.get(MODULE)
    expected = filename.parent / 'utils' / 'torch_functional.py'
    if (not isinstance(functional, types.ModuleType) or functional.__name__ != MODULE
            or functional.__package__ != 'verl.utils' or functional.__file__ is None
            or Path(functional.__file__).resolve() != expected
            or not isinstance(functional.__spec__, ModuleSpec)
            or functional.__spec__.name != MODULE or functional.__spec__.origin is None
            or Path(functional.__spec__.origin).resolve() != expected
            or getattr(functional.__spec__, '_initializing', False)
            or hashlib.sha256(expected.read_bytes()).hexdigest() != MODULE_SHA256):
        raise UnsupportedAdapterVersion('completed verl functional must belong to the exact root package')
    # Reuse all existing strict functional/source/runtime/owner/version checks.
    return patch_functional(functional)


def register(register_module_patch):
    if enabled():
        register_module_patch(ROOT, patch_root)
