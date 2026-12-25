"""Opt into protocol 5 for the three verl FSDP checkpoint payloads only."""
import ast
import copy
import hashlib
import inspect
import os
from pathlib import Path
import textwrap
import types

from ._common import UnsupportedAdapterVersion, replace, require_version, required_patch

MODULE = 'verl.utils.checkpoint.fsdp_checkpoint_manager'
SOURCE = '72afa38272a99962ae9850afabe5b7353fc558b24cce9aaf77825bbe86bc749e'


_RUNTIME_METHODS = ("get_rope_index", "get_vision_position_ids")


def _without_bound_methods(processor):
    # ProcessorMixin.to_dict deep-copies attributes before filtering by the
    # constructor. A method bound to the processor pulls the whole processor
    # (including the tokenizer it normally excludes) back into that copy.
    names = [k for k in _RUNTIME_METHODS if k in vars(processor)]
    if not names:
        return processor
    saved = set(inspect.signature(type(processor).__init__).parameters)
    saved.update(type(processor).get_attributes())
    if any(k in saved or not isinstance(vars(processor)[k], types.MethodType)
           or vars(processor)[k].__self__ is not processor for k in names):
        return processor
    view = copy.copy(processor)
    if type(view) is not type(processor) or vars(view) is vars(processor):
        raise RuntimeError("processor copy must own its attribute dictionary")
    for name in names:
        del vars(view)[name]
    return view


def _save_processor(processor, path):
    cls = type(processor)
    if (cls.__module__ == "transformers.models.qwen3_vl.processing_qwen3_vl"
            and cls.__name__ == "Qwen3VLProcessor"):
        from transformers.processing_utils import ProcessorMixin
        from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
        if (cls is Qwen3VLProcessor and cls.save_pretrained is ProcessorMixin.save_pretrained
                and cls.to_dict is ProcessorMixin.to_dict
                and "save_pretrained" not in vars(processor) and "to_dict" not in vars(processor)
                and hashlib.sha256(Path(inspect.getfile(ProcessorMixin)).read_bytes()).hexdigest()
                == "6548b2f641dcff202dcf100ca166bade3b8f2cc9f7cfcde6aa4b3f06be7d3436"):
            processor = _without_bound_methods(processor)
    return processor.save_pretrained(path)


def _sharded_state_dict(model, torch, fsdp_version):
    """A final value forward can leave the critic gathered on every rank."""
    if fsdp_version(model) == 2:
        fsdp = torch.distributed.fsdp.FSDPModule
        with torch.no_grad():
            for child in reversed(list(model.modules())):
                if isinstance(child, fsdp):
                    child.reshard()
    return model.state_dict()


def _build(original, *, sparse=False):
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and ast.unparse(node.func) == 'torch.save']
    targets = {(ast.unparse(a), ast.unparse(b)) for call in calls
               if not call.keywords and len(call.args) == 2 for a, b in [call.args]}
    if len(calls) != 3 or targets != {('model_state_dict', 'model_path'),
                                     ('optimizer_state_dict', 'optim_path'),
                                     ('extra_state_dict', 'extra_path')}:
        raise UnsupportedAdapterVersion('FSDP save calls changed')
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node) == 'self.model.state_dict()':
            node.func = ast.Name(id='_jv_sharded_state_dict', ctx=ast.Load())
            node.args = [ast.parse(name, mode='eval').body
                         for name in ('self.model', 'torch', 'fsdp_version')]
        if (sparse and isinstance(node, ast.Call) and
                ast.unparse(node.func) == 'self.processing_class.save_pretrained'):
            node.args.insert(0, ast.parse('self.processing_class', mode='eval').body)
            node.func = ast.Name(id='_jv_save_processor', ctx=ast.Load())
    for call in calls:
        call.keywords.append(ast.keyword(arg='pickle_protocol', value=ast.Constant(5)))
        if sparse and ast.unparse(call.args[1]) in ('model_path', 'optim_path'):
            call.args.insert(0, call.func)
            call.func = ast.Name(id='_jv_sparse_save', ctx=ast.Load())
    if sparse:
        body = tree.body[0].body
        barriers = [i for i, node in enumerate(body)
                    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and ast.unparse(node.value.func) == 'torch.distributed.barrier']
        # The two direct barriers surround this rank's entire local save.
        # A plain serializer without distributed code uses the whole body.
        if barriers and len(barriers) != 2:
            raise UnsupportedAdapterVersion('FSDP local save barriers changed')
        start, end = (barriers[0] + 1, barriers[1]) if barriers else (0, len(body))
        scope = ast.parse('with _jv_pending_saves() as _jv_sparse_save: pass').body[0]
        scope.body = body[start:end]
        if not all(any(n is call for n in ast.walk(scope)) for call in calls):
            raise UnsupportedAdapterVersion('FSDP save outside local file scope')
        body[start:end] = [scope]
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, original.__code__.co_firstlineno - 1)
    container = compile(tree, original.__code__.co_filename, 'exec', dont_inherit=True)
    code, = (item for item in container.co_consts if isinstance(item, types.CodeType))
    namespace = dict(original.__globals__, _jv_sharded_state_dict=_sharded_state_dict)
    if sparse:
        from .sparse_checkpoint import pending_saves
        namespace.update(_jv_pending_saves=pending_saves, _jv_save_processor=_save_processor)
    result = types.FunctionType(code, namespace, original.__name__, original.__defaults__)
    result.__qualname__ = original.__qualname__
    result.__annotations__ = original.__annotations__
    result.__kwdefaults__ = original.__kwdefaults__
    result._jittor_verl_protocol5 = True
    return result


@required_patch
def patch(module):
    from . import SUPPORTED_VERSIONS
    require_version('verl', SUPPORTED_VERSIONS)
    owner = module.FSDPCheckpointManager
    current = vars(owner)['save_checkpoint']
    if getattr(current, '_jittor_verl_protocol5', False):
        return False
    if (hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != SOURCE
            or current.__globals__ is not vars(module) or current.__closure__ or hasattr(current, '__wrapped__')):
        raise UnsupportedAdapterVersion('unexpected FSDP checkpoint source or wrapper')
    sparse = os.environ.get('JITTOR_VERL_SPARSE_CHECKPOINT', '0')
    if sparse not in ('0', '1'):
        raise ValueError('JITTOR_VERL_SPARSE_CHECKPOINT must be 0 or 1')
    if sparse == '1' and not callable(getattr(module.torch, 'compat_report_torch_api_version', None)):
        raise UnsupportedAdapterVersion('sparse FSDP output requires Jittor Torch serialization')
    replace(owner, 'save_checkpoint', _build(current, sparse=sparse == '1'), current)
    return True


def register(register_module_patch):
    value = os.environ.get('JITTOR_VERL_CHECKPOINT_PROTOCOL5', '0')
    if value not in ('0', '1'):
        raise ValueError('JITTOR_VERL_CHECKPOINT_PROTOCOL5 must be 0 or 1')
    if value != '1' and os.environ.get('JITTOR_VERL_SPARSE_CHECKPOINT', '0') != '0':
        raise ValueError('sparse FSDP output requires JITTOR_VERL_CHECKPOINT_PROTOCOL5=1')
    if value == '1':
        register_module_patch(MODULE, patch)
