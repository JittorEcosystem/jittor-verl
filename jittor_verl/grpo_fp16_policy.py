"""Select the upstream engine's existing unscaled FP16/finite-gradient branch.

The original model/optimizer builder executes exactly once. Its actual FP16
parameters and optimizer are unchanged. Setting its private scaler policy to
None selects original loss.backward + finite-norm conditional optimizer.step;
no replacement public scaler, loss, gradient or clipping arithmetic is supplied.
"""
import ast
import functools
import hashlib
import os
from pathlib import Path
import types
import weakref
from ._common import (UnsupportedAdapterVersion, require_version, required_patch,
                      replace, replace_bound_aliases)

ENGINE = 'verl.workers.engine.fsdp.transformer_impl'
ENGINE_SHA = '79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe'
FLAG = 'JITTOR_VERL_UNSCALED_FP16'
_INSTALLED = weakref.WeakKeyDictionary()


def _code_contract(code):
    constants = tuple(_code_contract(value) if isinstance(value, types.CodeType) else value
                      for value in code.co_consts)
    return (code.co_code, constants, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_argcount, code.co_kwonlyargcount,
            getattr(code, 'co_posonlyargcount', 0), code.co_flags,
            getattr(code, 'co_exceptiontable', b''))


def patch_engine(module):
    if os.environ.get(FLAG) != '1':
        return False
    require_version('verl', frozenset(('0.9.1',)))
    path = Path(module.__file__)
    if module.__name__ != ENGINE or hashlib.sha256(path.read_bytes()).hexdigest() != ENGINE_SHA:
        raise UnsupportedAdapterVersion('unscaled FP16 engine source changed')
    owner = module.FSDPEngine
    original = vars(owner)['_build_model_optimizer']
    installed = _INSTALLED.get(owner)
    if installed is not None and original is installed:
        return False
    if (not isinstance(original, types.FunctionType) or original.__globals__ is not vars(module)
            or original.__module__ != ENGINE or original.__closure__ or hasattr(original, '__wrapped__')):
        raise UnsupportedAdapterVersion('unscaled FP16 original builder owner changed')
    code = compile(path.read_text(), str(path), 'exec', dont_inherit=True)
    cls = next(value for value in code.co_consts
               if isinstance(value, types.CodeType) and value.co_name == 'FSDPEngine')
    expected = next(value for value in cls.co_consts
                    if isinstance(value, types.CodeType) and value.co_name == '_build_model_optimizer')
    if _code_contract(original.__code__) != _code_contract(expected):
        raise UnsupportedAdapterVersion('unscaled FP16 original builder runtime code changed')

    @functools.wraps(original)
    def build(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        if self.optimizer is None:
            from .cuda_evidence import write_execution_evidence
            write_execution_evidence('fp16-policy', dict(
                policy='REFERENCE_ORIGINAL', optimizer_present=False,
                original_builder_called_once=True, original_engine_source_SHA=ENGINE_SHA,
                actual_autocast_dtype=str(self._autocast_dtype),
                original_scaler_preserved=True, unscaled_training_applied=False,
                dynamic_AMP_supported_claim=False))
            return result
        if self._autocast_dtype != module.torch.float16:
            raise ValueError('this explicit unscaled training policy requires actual FP16 engine dtype')
        previous = self.scaler
        self.scaler = None
        if self.scaler is not None:
            raise RuntimeError('original unscaled FP16 branch was not selected')
        from .cuda_evidence import write_execution_evidence
        write_execution_evidence('fp16-policy', dict(
            policy='UNSCALED_FP16', optimizer_present=True, unscaled_training_applied=True, original_builder_called_once=True,
            original_engine_source_SHA=ENGINE_SHA, original_builder_result_preserved=True,
            actual_autocast_dtype=str(self._autocast_dtype),
            previous_scaler_type=None if previous is None else type(previous).__module__+'.'+type(previous).__qualname__,
            scaler_after=None, original_finite_norm_step_branch=True,
            dynamic_AMP_supported_claim=False, dynamic_AMP_checkpoint_claim=False))
        return result

    from jittor.compat.module_patcher import patch_method
    patch_method(owner, '_build_model_optimizer', build, expected=original)
    _INSTALLED[owner] = build
    return True


QWEN_G_MODULE = 'verl.models.transformers.qwen3_5'
QWEN_G_SHA = 'a6abf55ac6dd846e2d8691d75eab09ef95885394ac84d532185f2ca78dacb99f'
QWEN_G_NAME = 'qwen3_5_gated_delta_net_forward'
QWEN_G_FLAG = 'JITTOR_VERL_QWEN35_FP32_G'
_G_INSTALLED = weakref.WeakKeyDictionary()


def _fp32_qwen_g(self, a, torch, F):
    # Preserve native-Torch/CPU calls. Protect the original explicit-FP32
    # g expression from ambient CUDA autocast; parameters remain unchanged.
    if (not callable(getattr(torch, 'compat_report_torch_api_version', None))
            or torch.device(str(a.device)).type != 'cuda'):
        return -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    with torch.autocast(device_type='cuda', enabled=False):
        return -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)


_G_HELPER_OWNER = _fp32_qwen_g
_G_HELPER_CODE = _code_contract(_fp32_qwen_g.__code__)


@required_patch
def patch_qwen_g(module):
    if os.environ.get(QWEN_G_FLAG, '0') != '1':
        return False
    require_version('verl', frozenset(('0.9.1',)))
    path = Path(module.__file__)
    source = path.read_bytes()
    if module.__name__ != QWEN_G_MODULE or hashlib.sha256(source).hexdigest() != QWEN_G_SHA:
        raise UnsupportedAdapterVersion('original Qwen g consumer source changed')
    if (_fp32_qwen_g is not _G_HELPER_OWNER
            or _code_contract(_fp32_qwen_g.__code__) != _G_HELPER_CODE
            or _fp32_qwen_g.__defaults__ is not None or _fp32_qwen_g.__closure__ is not None):
        raise UnsupportedAdapterVersion('owned Qwen g helper changed')
    current = vars(module).get(QWEN_G_NAME)
    previous = _G_INSTALLED.get(module)
    if previous is not None:
        original, replacement, contract = previous
        if current is replacement:
            if (current.__globals__ is not vars(module) or current.__defaults__ != (None,) * 4
                    or current.__kwdefaults__ is not None
                    or _code_contract(current.__code__) != contract
                    or tuple(cell.cell_contents for cell in (current.__closure__ or ())) != (_fp32_qwen_g,)):
                raise UnsupportedAdapterVersion('owned Qwen g consumer changed')
            return False
        if current is not original:
            raise UnsupportedAdapterVersion('external Qwen g consumer must not be overwritten')
    compiled = compile(source, str(path), 'exec', dont_inherit=True)
    expected = next(c for c in compiled.co_consts if isinstance(c, types.CodeType) and c.co_name == QWEN_G_NAME)
    if (not isinstance(current, types.FunctionType) or current.__globals__ is not vars(module)
            or current.__module__ != module.__name__ or current.__qualname__ != QWEN_G_NAME
            or current.__closure__ is not None or hasattr(current, '__wrapped__')
            or current.__defaults__ != (None,) * 4 or current.__kwdefaults__ is not None
            or _code_contract(current.__code__) != _code_contract(expected)):
        raise UnsupportedAdapterVersion('original Qwen g runtime owner/code/defaults changed')
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == QWEN_G_NAME)
    target = ast.dump(ast.parse('-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)', mode='eval').body)
    count = 0
    class Rewrite(ast.NodeTransformer):
        def visit_Assign(self, node):
            nonlocal count
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == 'g' and ast.dump(node.value) == target):
                count += 1
                node.value = ast.copy_location(ast.parse('_jittor_fp32_g(self, a, torch, F)', mode='eval').body, node.value)
                return node
            return self.generic_visit(node)
    Rewrite().visit(function)
    if count != 1 or function.decorator_list:
        raise UnsupportedAdapterVersion('original Qwen g expression count/decorators changed')
    function.returns = None
    for argument in list(function.args.posonlyargs) + function.args.args + function.args.kwonlyargs:
        argument.annotation = None
    factory = ast.parse('def _make(_jittor_fp32_g):\n    pass\n')
    factory.body[0].body = [function, ast.Return(ast.Name(id=QWEN_G_NAME, ctx=ast.Load()))]
    ast.fix_missing_locations(factory)
    namespace = {}
    exec(compile(factory, str(path), 'exec', dont_inherit=True), current.__globals__, namespace)
    replacement = namespace['_make'](_fp32_qwen_g)
    functools.update_wrapper(replacement, current)
    replacement.__defaults__, replacement.__kwdefaults__ = current.__defaults__, current.__kwdefaults__
    replace(module, QWEN_G_NAME, replacement, current)
    replace_bound_aliases('verl', QWEN_G_NAME, current, replacement)
    _G_INSTALLED[module] = (current, replacement, _code_contract(replacement.__code__))
    return True


def register(register_module_patch):
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise ValueError(FLAG + ' must be 0 or 1')
    if value == '1':
        if os.environ.get('JITTOR_VERL_GRPO_INITIAL_SCALE') is not None:
            raise ValueError('unscaled FP16 and an explicit scaler scale are mutually exclusive')
        register_module_patch(ENGINE, required_patch(patch_engine))

    g_value = os.environ.get(QWEN_G_FLAG, '0')
    if g_value not in ('0', '1'):
        raise ValueError(QWEN_G_FLAG + ' must be 0 or 1')
    if g_value == '1':
        register_module_patch(QWEN_G_MODULE, patch_qwen_g)
