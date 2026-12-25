"""Private, pinned verl field assembly using existing public tensor operations.

Only pinned engine, response, trainer and PPO-loss consumers are adapted.
No public NativeVar/NestedTensor or TensorDict method is installed.
"""
import ast
from functools import update_wrapper
import hashlib
import operator
import os
from pathlib import Path
import sys
import types
import weakref

from ._common import (require_version, required_patch, replace,
                      replace_bound_aliases, UnsupportedAdapterVersion)
from .jagged_loss_mask import _code_contract
from .jagged_positions import _position_is_dense, _position_requires_grad, _ragged_dimension

FLAG = 'JITTOR_VERL_JAGGED_ENGINE_FIELDS'
ENGINE = 'verl.workers.engine.fsdp.transformer_impl'
PADDING = 'verl.workers.utils.padding'
TRAINER = 'verl.trainer.ppo.v1.trainer_base'
LOSSES = 'verl.workers.utils.losses'
REPORT_UTILS = 'verl.workers.engine.utils'
REPORT_UTILS_PIN = '36f51f13be7b1c0c0040aa97356b9151963f3d83e41243f51f6d379c3d3704e8'
PINS = {
    LOSSES: 'c6dfeb10900054e96b432633b975f3e3a535d3358a4ad13eeda9f730c5942d4a',
    ENGINE: '79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe',
    PADDING: '4e29a4af7d6f7a2182cbd45536df5c3423745e925d0cd3bb151440dbfba8fbcc',
    TRAINER: 'f6c18e2056f6ae2f3fa5436ab24a97ff2c90f8d4bc59bf4f82cb20f80a77baf9',
}
_SPECS = {
    LOSSES: ((None, 'ppo_loss', (None,)), (None, 'value_loss', (None,))),
    ENGINE: (('FSDPEngineWithLMHead', 'prepare_model_inputs', None),
             ('FSDPEngineWithLMHead', 'prepare_model_outputs', None),
             ('FSDPEngineWithLMHead', 'forward_step', None),
             ('FSDPEngineWithValueHead', 'prepare_model_outputs', None)),
    PADDING: ((None, 'build_attention_mask_from_nested', (None,)),
              (None, 'no_padding_2_padding', None),
              (None, 'response_from_nested', None),
              (None, 'response_to_nested', None)),
    TRAINER: (('PPOTrainer', '_compute_metrics', None),
              ('PPOTrainer', '_compute_old_log_prob', None),
              ('PPOTrainer', '_compute_advantage', None),
              ('PPOTrainer', '_log_rollout_data', None)),
}
_PATCHES = weakref.WeakKeyDictionary()


def enabled():
    value = os.environ.get(FLAG, '0')
    if value not in ('0', '1'):
        raise UnsupportedAdapterVersion(FLAG + ' must be absent, 0 or 1')
    return value == '1'


def _integers(value, torch, name):
    if (not _position_is_dense(value, torch) or value.dim() != 1
            or value.dtype != torch.int64 or _position_requires_grad(value, torch) is not False):
        raise ValueError('private engine ' + name + ' requires actual no-grad int64 metadata')
    result = value.detach().cpu().tolist()
    if any(type(item) is not int for item in result):
        raise ValueError('private engine ' + name + ' requires actual integer values')
    return result


def _padded_field(field, padding, output_size, torch, kind):
    """Assemble only proven token/position fields with public constant pad+stack."""
    from jittor.compat.torch import nested_tensor_type
    if kind not in ('input_ids', 'position_ids') or not isinstance(field, nested_tensor_type()):
        raise ValueError('private engine padding requires its canonical token/position field')
    shape, values = field.shape, field.values()
    rank = field.dim()
    if (rank not in ((2,) if kind == 'input_ids' else (2, 3)) or len(shape) != rank
            or type(shape[0]) is not int or not _ragged_dimension(shape[-1], torch)
            or (rank == 3 and (type(shape[1]) is not int or shape[1] != 4))
            or not _position_is_dense(values, torch) or values.dim() != rank - 1
            or values.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or field.dtype != values.dtype or field.device != values.device
            or _position_requires_grad(field, torch) is not False):
        raise ValueError('private engine padding requires unchanged integer token/position geometry')
    dimensions = tuple(operator.index(item) for item in output_size)
    if (any(isinstance(item, bool) for item in output_size) or len(dimensions) != rank
            or dimensions[0] != shape[0] or (rank == 3 and dimensions[1] != 4)
            or dimensions[-1] < 0):
        raise ValueError('private engine padded output dimensions differ from its field contract')
    offsets = _integers(field.offsets(), torch, 'offsets')
    if (len(offsets) != shape[0] + 1 or len(offsets) < 2 or offsets[0] != 0
            or any(a > b for a, b in zip(offsets, offsets[1:]))
            or offsets[-1] != values.shape[-1]):
        raise ValueError('private engine padding offsets must cover all original values')
    lengths = [b - a for a, b in zip(offsets, offsets[1:])]
    if field.lengths() is not None and _integers(field.lengths(), torch, 'lengths') != lengths:
        raise ValueError('private engine padding does not guess holes or truncated rows')
    rows = field.unbind(0)
    if len(rows) != shape[0]:
        raise ValueError('private engine padding actual rows differ from batch metadata')
    padded = []
    for row, length in zip(rows, lengths):
        expected = (length,) if rank == 2 else (4, length)
        if (not _position_is_dense(row, torch) or tuple(row.shape) != expected
                or row.dtype != values.dtype or row.device != values.device
                or _position_requires_grad(row, torch) is not False or length > dimensions[-1]):
            raise ValueError('private engine padding actual row geometry or device differs')
        out = torch.nn.functional.pad(row, (0, dimensions[-1] - length), mode='constant', value=padding)
        if (tuple(out.shape) != dimensions[1:] or out.dtype != values.dtype or out.device != values.device):
            raise ValueError('private engine public padding changed dtype, shape or device')
        padded.append(out)
    result = torch.stack(padded, dim=0)
    if tuple(result.shape) != dimensions or result.dtype != values.dtype or result.device != values.device:
        raise ValueError('private engine public stacking changed the padded field contract')
    return result


def _packed_rows(tensor, starts, lengths, torch):
    """Return real per-sample dense slices, preserving their ordinary autograd."""
    if not _position_is_dense(tensor, torch) or tensor.dim() not in (2, 3):
        raise ValueError('private engine packing requires actual padded scalar/logit rows')
    begins, sizes = _integers(starts, torch, 'starts'), _integers(lengths, torch, 'lengths')
    if (len(begins) != tensor.shape[0] or len(sizes) != tensor.shape[0]
            or any(start != 0 for start in begins)
            or any(length < 0 or length > tensor.shape[1] for length in sizes)):
        raise ValueError('private engine packing requires complete zero-start valid token prefixes')
    rows = []
    for index, (start, length) in enumerate(zip(begins, sizes)):
        row = tensor[index, start:start + length]
        if (tuple(row.shape) != (length,) + tuple(tensor.shape[2:])
                or row.dtype != tensor.dtype or row.device != tensor.device):
            raise ValueError('private engine public slice changed its real row contract')
        rows.append(row)
    return tuple(rows)


def _padded_scalar_field(field, torch, batch_size):
    """Pad only actual complete rank2 scalar fields, preserving device/grad."""
    from jittor.compat.torch import nested_tensor_type
    if not isinstance(field, nested_tensor_type()):
        raise TypeError('private trainer padding requires the canonical nested type')
    values = field.values()
    if (field.dim() != 2 or len(field.shape) != 2 or field.shape[0] != batch_size
            or not _ragged_dimension(field.shape[1], torch)
            or not _position_is_dense(values, torch) or values.dim() != 1
            or values.dtype != field.dtype or values.device != field.device
            or values.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32,
                                    torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64)):
        raise ValueError('private trainer padding requires unchanged scalar field geometry/dtype/device')
    _position_requires_grad(field, torch)  # Read real metadata; never fabricate a no-grad flag.
    offsets = _integers(field.offsets(), torch, 'trainer offsets')
    if (len(offsets) != batch_size + 1 or offsets[0] != 0
            or any(a > b for a, b in zip(offsets, offsets[1:]))
            or offsets[-1] != values.shape[0]):
        raise ValueError('private trainer offsets must cover the entire scalar buffer')
    lengths = [b - a for a, b in zip(offsets, offsets[1:])]
    if field.lengths() is not None and _integers(field.lengths(), torch, 'trainer lengths') != lengths:
        raise ValueError('private trainer padding does not infer holes or truncated rows')
    rows = field.unbind(0)
    if len(rows) != batch_size:
        raise ValueError('private trainer actual row count differs from its TensorDict batch')
    width = max(lengths)
    padded = []
    for row, length in zip(rows, lengths):
        if (not _position_is_dense(row, torch) or tuple(row.shape) != (length,)
                or row.dtype != values.dtype or row.device != values.device):
            raise ValueError('private trainer actual row metadata differs')
        item = torch.nn.functional.pad(row, (0, width - length), mode='constant', value=0.0)
        if tuple(item.shape) != (width,) or item.dtype != values.dtype or item.device != values.device:
            raise ValueError('public trainer padding changed its field contract')
        padded.append(item)
    result = torch.stack(padded, dim=0)
    if (tuple(result.shape) != (batch_size, width)
            or result.dtype != values.dtype or result.device != values.device):
        raise ValueError('public trainer stacking changed dtype/device/shape')
    return result


def _padded_tensordict(data, torch):
    """The pinned trainer/loss consumers use default zero padding, fixed [B]."""
    from tensordict import TensorDict, NonTensorDataBase
    from jittor.compat.torch import nested_tensor_type
    require_version('tensordict', frozenset(('0.10.0',)))
    shape = tuple(data.batch_size)
    if (type(data) is not TensorDict or len(shape) != 1
            or type(shape[0]) is not int or shape[0] <= 0):
        raise ValueError('private trainer padding requires its actual fixed one-dimensional TensorDict batch')
    canonical = nested_tensor_type()
    def convert(value):
        if isinstance(value, canonical):
            return _padded_scalar_field(value, torch, shape[0])
        if _position_is_dense(value, torch) or isinstance(value, NonTensorDataBase):
            return value
        raise TypeError('unknown field carrier in private trainer padding')
    # Public apply retains TensorDict keys, dense/non-tensor identities and batch
    # metadata. No TensorDict/Torch method or module attribute is changed.
    result = data.apply(convert)
    if type(result) is not TensorDict or tuple(result.batch_size) != shape:
        raise ValueError('public TensorDict apply changed the trainer batch contract')
    return result


def _detached_report(value, original, torch):
    """Detach only report carriers; the separately returned live loss is untouched."""
    from jittor.compat.torch import nested_tensor_type
    if isinstance(value, nested_tensor_type()):
        values, offsets, lengths = value.values(), value.offsets(), value.lengths()
        if (value.dim() != 2 or len(value.shape) != 2
                or type(value.shape[0]) is not int or value.shape[0] <= 0
                or not _ragged_dimension(value.shape[1], torch)
                or not _position_is_dense(values, torch) or values.dim() != 1
                or values.dtype != value.dtype or values.device != value.device
                or values.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)):
            raise ValueError('private report detach requires complete canonical scalar outputs')
        positions = _integers(offsets, torch, 'report offsets')
        if (lengths is not None or len(positions) != value.shape[0] + 1
                or positions[0] != 0 or positions[-1] != values.shape[0]
                or any(a > b for a, b in zip(positions, positions[1:]))):
            raise ValueError('private report detach does not infer holes or truncated buffers')
        detached = values.detach()
        result = torch.nested.nested_tensor_from_jagged(
            detached, offsets=offsets, lengths=lengths, jagged_dim=1)
        if (tuple(result.shape) != tuple(value.shape) or result.dtype != value.dtype
                or result.device != value.device or result.offsets() is not offsets
                or result.lengths() is not lengths or result.values().shape != values.shape
                or result.values().dtype != values.dtype or result.values().device != values.device
                or _position_requires_grad(result, torch) is not False):
            raise ValueError('public report detach changed original metadata or retained a graph')
        return result
    if isinstance(value, dict):
        return {key: _detached_report(item, original, torch) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_detached_report(item, original, torch) for item in value)
    return original(value)


def _require_original_report_detach(module):
    owner = sys.modules.get(REPORT_UTILS)
    function = getattr(module, 'detach_tree', None)
    if not isinstance(owner, types.ModuleType) or not getattr(owner, '__file__', None):
        raise UnsupportedAdapterVersion('original engine report helper owner is missing')
    filename = Path(owner.__file__); source = filename.read_bytes()
    if (hashlib.sha256(source).hexdigest() != REPORT_UTILS_PIN
            or not isinstance(function, types.FunctionType)
            or function is not vars(owner).get('detach_tree')
            or function.__module__ != REPORT_UTILS or function.__qualname__ != 'detach_tree'
            or function.__globals__ is not vars(owner) or function.__closure__ is not None
            or function.__defaults__ is not None or function.__kwdefaults__ is not None
            or hasattr(function, '__wrapped__')
            or _code_contract(function.__code__) != _code_contract(
                _original_code(source, str(filename), None, 'detach_tree'))):
        raise UnsupportedAdapterVersion('original engine report helper source/runtime changed')


def _original_code(source, filename, owner_name, name):
    code = compile(source, filename, 'exec', dont_inherit=True, optimize=sys.flags.optimize)
    if owner_name is not None:
        code = next(item for item in code.co_consts if isinstance(item, types.CodeType) and item.co_name == owner_name)
    return next(item for item in code.co_consts if isinstance(item, types.CodeType) and item.co_name == name)


def _rewrite_calls(scope, mapping):
    patterns = {ast.dump(ast.parse(old, mode='eval').body): (old, new) for old, new in mapping.items()}
    counts = {old: 0 for old in mapping}
    class Rewrite(ast.NodeTransformer):
        def visit_Call(self, node):
            match = patterns.get(ast.dump(node))
            if match is not None:
                old, new = match
                counts[old] += 1
                return ast.copy_location(ast.parse(new, mode='eval').body, node)
            return self.generic_visit(node)
    Rewrite().visit(scope)
    if any(count != 1 for count in counts.values()):
        raise UnsupportedAdapterVersion('original private engine expression count changed: ' + repr(counts))


def _prepare(original, source, filename, owner_name, name):
    tree = ast.parse(source)
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner_name) if owner_name else tree
    function = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)
    if function.decorator_list:
        raise UnsupportedAdapterVersion('original private engine decorators changed')
    if name == 'prepare_model_inputs':
        _rewrite_calls(function, {
            'input_ids.offsets().diff()': 'torch.diff(input_ids.offsets())',
            'torch.nested.to_padded_tensor(input_ids, padding=pad_token_id, output_size=(batch_size, max_seq_len))':
                "_jittor_pad_field(input_ids, pad_token_id, (batch_size, max_seq_len), torch, 'input_ids')",
            'torch.nested.to_padded_tensor(position_ids, padding=0, output_size=(batch_size, 4, max_seq_len))':
                "_jittor_pad_field(position_ids, 0, (batch_size, 4, max_seq_len), torch, 'position_ids')",
            'torch.nested.to_padded_tensor(position_ids, padding=0, output_size=(batch_size, max_seq_len))':
                "_jittor_pad_field(position_ids, 0, (batch_size, max_seq_len), torch, 'position_ids')",
        })
    elif name == 'forward_step':
        # TensorDict's positional-int parser differs from Tensor.to(int).
        # Preserve the original getter and one whole TensorDict traversal.
        _rewrite_calls(function, {
            'micro_batch.to(get_device_id())':
                "micro_batch.to(torch.device(device_name, get_device_id()))",
            'detach_tree(model_output)': '_jittor_detach_report(model_output, detach_tree, torch)',
        })
    elif name == 'build_attention_mask_from_nested':
        _rewrite_calls(function, {'input_ids.offsets().diff()': 'torch.diff(input_ids.offsets())'})
    elif name == 'no_padding_2_padding':
        _rewrite_calls(function, {
            'prompt_ids.offsets().diff()': 'torch.diff(prompt_ids.offsets())',
            'response_ids.offsets().diff()': 'torch.diff(response_ids.offsets())',
            'prompt_lens.eq(0)': 'torch.eq(prompt_lens, 0)',
        })
    elif name == 'value_loss':
        _rewrite_calls(function, {
            'data.select("values", "returns", "response_mask").to_padded_tensor()':
                '_jittor_pad_data(data.select("values", "returns", "response_mask"), torch)',
        })
    elif name == 'ppo_loss':
        _rewrite_calls(function, {
            'data.select(*fields).to_padded_tensor()': '_jittor_pad_data(data.select(*fields), torch)',
        })
    elif name in ('response_from_nested', 'response_to_nested'):
        _rewrite_calls(function, {'response_mask.offsets().diff()': 'torch.diff(response_mask.offsets())'})
    elif name == '_log_rollout_data':
        _rewrite_calls(function, {
            "data['rm_scores'].sum(dim=1)":
                "torch.sum(_jittor_pad_data(data.select('rm_scores'), torch)['rm_scores'], dim=1)",
        })
    elif name == '_compute_metrics':
        _rewrite_calls(function, {
            "data['prompts'].offsets().diff()": "torch.diff(data['prompts'].offsets())",
            "data['responses'].offsets().diff()": "torch.diff(data['responses'].offsets())",
            'data.to_padded_tensor()': '_jittor_pad_data(data, torch)',
        })
    elif name in ('_compute_old_log_prob', '_compute_advantage'):
        _rewrite_calls(function, {'data.to_padded_tensor()': '_jittor_pad_data(data, torch)'})
    elif owner_name == 'FSDPEngineWithValueHead' and name == 'prepare_model_outputs':
        # The padded critic packs scalar values, using the same valid prefixes as the actor.
        _rewrite_calls(function, {
            'cu_seqlens.diff()': 'torch.diff(cu_seqlens)',
            'torch.nested.narrow(values, 1, starts, seq_lengths, layout=torch.jagged)':
                '_jittor_pack_rows(values, starts, seq_lengths, torch)',
            'torch.cat([t for t in values.unbind()])': 'torch.cat(values)',
        })
    else:
        outer = next(node for node in function.body if isinstance(node, ast.If)
                     and isinstance(node.test, ast.Name) and node.test.id == 'use_remove_padding')
        fused = outer.orelse[0]
        if not isinstance(fused, ast.If) or ast.dump(fused.test) != ast.dump(ast.Name(id='use_fused_kernels', ctx=ast.Load())):
            raise UnsupportedAdapterVersion('original padded LM-head output branch changed')
        # Only the current padded non-fused branch; fused and value-head bodies remain untouched.
        branch = ast.Module(body=fused.orelse, type_ignores=[])
        mapping = {'cu_seqlens.diff()': 'torch.diff(cu_seqlens)'}
        for field in ('logits', 'entropy', 'sum_pi_squared'):
            mapping['torch.nested.narrow(' + field + ', 1, starts, seq_lengths, layout=torch.jagged)'] = (
                '_jittor_pack_rows(' + field + ', starts, seq_lengths, torch)')
            mapping['torch.cat([t for t in ' + field + '.unbind()])'] = 'torch.cat(' + field + ')'
        _rewrite_calls(branch, mapping)
    add_inputs = None
    if name == '_compute_advantage' and os.environ.get('JITTOR_VERL_GDPO_V1_INPUTS') == '1':
        from .gdpo_v1_inputs import add_inputs, attach_inputs
        attach_inputs(function)
    function.returns = None
    for argument in list(function.args.posonlyargs) + function.args.args + function.args.kwonlyargs:
        argument.annotation = None
    if owner_name is not None or name in ('ppo_loss', 'value_loss'):
        factory = ast.parse('def _make(_jittor_pad_field, _jittor_pack_rows, _jittor_pad_data, _jittor_detach_report, _jittor_verl_add_gdpo_inputs):\n    pass\n')
        factory.body[0].body = [function, ast.Return(ast.Name(id=name, ctx=ast.Load()))]
        tree = factory
    else:
        tree = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(tree)
    namespace = {}
    exec(compile(tree, filename, 'exec', dont_inherit=True), original.__globals__, namespace)
    result = namespace['_make'](_padded_field, _packed_rows, _padded_tensordict, _detached_report, add_inputs) if owner_name is not None or name in ('ppo_loss', 'value_loss') else namespace[name]
    update_wrapper(result, original)
    result.__defaults__, result.__kwdefaults__ = original.__defaults__, original.__kwdefaults__
    return result


@required_patch
def patch_module(module):
    if not enabled():
        return False
    require_version('verl', frozenset(('0.9.1',)))
    if module.__name__ not in _SPECS:
        raise UnsupportedAdapterVersion('unknown private engine field module')
    filename = Path(module.__file__); source = filename.read_bytes()
    if hashlib.sha256(source).hexdigest() != PINS[module.__name__]:
        raise UnsupportedAdapterVersion('original private engine field source changed')
    if module.__name__ == ENGINE:
        _require_original_report_detach(module)
    records = _PATCHES.setdefault(module, {})
    plans = []
    for owner_name, name, defaults in _SPECS[module.__name__]:
        owner = getattr(module, owner_name, None) if owner_name else module
        current = vars(owner).get(name) if isinstance(owner, (type, types.ModuleType)) else None
        previous = records.get((owner_name, name))
        if previous is not None:
            original, replacement, contract, closure = previous
            if current is replacement:
                if (_code_contract(current.__code__) != contract or current.__globals__ is not vars(module)
                        or current.__defaults__ != defaults or current.__kwdefaults__ is not None
                        or tuple(cell.cell_contents for cell in (current.__closure__ or ())) != closure):
                    raise UnsupportedAdapterVersion('owned private engine field consumer changed')
                continue
            if current is not original:
                raise UnsupportedAdapterVersion('external private engine field consumer must not be overwritten')
        qualname = owner_name + '.' + name if owner_name else name
        if (not isinstance(current, types.FunctionType) or current.__globals__ is not vars(module)
                or current.__module__ != module.__name__ or current.__qualname__ != qualname
                or current.__closure__ is not None or hasattr(current, '__wrapped__')
                or current.__defaults__ != defaults or current.__kwdefaults__ is not None
                or _code_contract(current.__code__) != _code_contract(
                    _original_code(source, str(filename), owner_name, name))):
            raise UnsupportedAdapterVersion('original private engine field runtime or owner changed')
        plans.append((owner_name, owner, name, current, _prepare(current, source, str(filename), owner_name, name)))
    # All source/runtime/AST checks and clones finish before the first installation.
    for owner_name, owner, name, original, replacement in plans:
        replace(owner, name, replacement, original)
        if owner is module:
            replace_bound_aliases('verl', name, original, replacement)
        records[owner_name, name] = (original, replacement, _code_contract(replacement.__code__),
                         tuple(cell.cell_contents for cell in (replacement.__closure__ or ())))
    return bool(plans)


def register(register_module_patch):
    if enabled():
        register_module_patch(PADDING, patch_module)
        register_module_patch(ENGINE, patch_module)
        register_module_patch(TRAINER, patch_module)
        register_module_patch(LOSSES, patch_module)
