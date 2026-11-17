"""Opt-in public jagged-position construction for exact verl 0.9.1.

Downstream-private ownership: padding.py constructs multi-axis positions using
as_nested_tensor's first ragged axis; BaseEngine subsequently invokes a helper
that changes only private metadata. This policy constructs the requested axis
through public Torch APIs instead and replaces that workaround with validation and narrowly proven transport reconstruction.
It never mutates framework objects or installs an operator. Candidate owned
patches and the independent native oracle use the same prepare() output.

Upstream: verl-project/verl 1876b06d0a3e4e71e06230be10af14492ca8a75b.
Default off. Host contracts are not device or PPO numerical acceptance.
Revalidate when upstream helpers, public nested APIs, or module-patcher change.
"""
import ast
from functools import update_wrapper
import hashlib
import inspect
import os
from pathlib import Path
import sys
import types

from ._common import (require_version, required_patch, replace,
                      replace_bound_aliases, UnsupportedAdapterVersion)


SUPPORTED_VERSIONS = frozenset(("0.9.1",))
FLAG = "VERL_CORRECT_JAGGED_POSITIONS"
POLICY = "verl_v091_public_jagged_position_construction_v2"
TU_MODULE = "verl.utils.tensordict_utils"
PADDING_MODULE = "verl.workers.utils.padding"
MODULE_SHA256 = {
    TU_MODULE: "4dc4c321a51e256232751ddb5cb2a2be129076e7f02f36a685fcad6d0d98f5f1",
    PADDING_MODULE: "4e29a4af7d6f7a2182cbd45536df5c3423745e925d0cd3bb151440dbfba8fbcc",
}
FUNCTION_SHA256 = {
    "nested_tensor_from_tensor_list": "470ebbd5276a24fdceebc62d093619d0054f2eb63f9c3209128f2e1bd18cd8a0",
    "maybe_fix_3d_position_ids": "dc8fa98190805633010a81a926e8d296da2a0b136f5db61160bb4c39d2de9397",
    "left_right_2_no_padding": "8b09e2ef9bb544fa95661223f7d002e6cd8ec76b250b0ca6335916d5082acf87",
}


def enabled():
    value = os.environ.get(FLAG, "0")
    if value not in ("0", "1"):
        raise UnsupportedAdapterVersion(FLAG + " must be absent, 0 or 1")
    return value == "1"


def _offset_list(tensor):
    offsets = tensor.offsets()
    if offsets.device != tensor.values().device:
        raise ValueError("jagged position offsets and values must share a device")
    if offsets.dim() != 1:
        raise ValueError("jagged position offsets must be one-dimensional")
    result = offsets.detach().cpu().tolist()
    if (len(result) < 2 or any(type(value) is not int for value in result)
            or result[0] != 0 or any(a > b for a, b in zip(result, result[1:]))):
        raise ValueError("jagged position offsets must be zero-based nondecreasing integers")
    return result


def _ragged_dimension(size, torch):
    # Public shape representations: native Torch SymInt; current frontend -1.
    # Never infer a ragged axis from an arbitrary mismatching integer dimension.
    if isinstance(size, int):
        return type(size) is int and size == -1
    return isinstance(size, torch.SymInt)


def _contiguous_lengths(tensor, offsets):
    lengths = tensor.lengths()
    if lengths is not None:
        if lengths.dim() != 1 or lengths.device != tensor.values().device:
            raise ValueError("jagged position lengths must be one-dimensional and share the values device")
        observed = lengths.detach().cpu().tolist()
        if (any(type(value) is not int for value in observed)
                or observed != [b - a for a, b in zip(offsets, offsets[1:])]):
            raise ValueError("jagged positions must have contiguous lengths matching offsets")


def _position_storage_pointer(value, torch):
    """Read the real address through the public Tensor API without migration.

    Public nested accessors may return a genuine native Var rather than the
    Torch frontend subclass. Its storage is still the same real allocation;
    invoking the public unbound Tensor method needs no wrapping or class edit.
    """
    pointer = getattr(value, "data_ptr", None)
    if callable(pointer):
        device = str(value.device)
        result = int(pointer())
        if str(value.device) != device:
            raise ValueError("position pointer read changed its tensor device")
        return result
    import jittor as jt
    if not isinstance(value, jt.Var):
        raise TypeError("position storage requires a real Tensor or native Var")
    # Synchronize the existing placement before observing physical residency.
    # Neither sync nor the public unbound method requests a CPU/device move.
    device = str(value.device)
    value.sync(False, False)
    if str(value.device) != device:
        raise ValueError("position synchronization changed its tensor device")
    placement = (device, value.location())
    result = int(torch.Tensor.data_ptr(value))
    if (str(value.device), value.location()) != placement:
        raise ValueError("position pointer read changed native storage residency")
    return result


def _position_is_dense(value, torch):
    if isinstance(value, torch.Tensor):
        return True
    import jittor as jt
    return isinstance(value, jt.Var)


def _position_is_nested(value, torch):
    if isinstance(value, torch.Tensor):
        result = value.is_nested
        if type(result) is not bool:
            raise TypeError("position nested metadata must be a real boolean")
        return result
    from jittor.compat.torch import nested_tensor_type
    if isinstance(value, nested_tensor_type()):
        return True
    import jittor as jt
    if isinstance(value, jt.Var):
        return False  # A real native dense Var, not a fabricated public field.
    raise TypeError("position metadata requires a real Tensor or public nested tensor")


def _position_requires_grad(value, torch):
    """Read actual dense flags; a public nested carrier has no aggregate flag."""
    if _position_is_dense(value, torch):
        result = value.requires_grad  # Preserves native requires-grad-disabled semantics.
        if type(result) is not bool:
            raise ValueError("jagged position gradient metadata must be a real boolean")
        return result
    from jittor.compat.torch import nested_tensor_type
    if not isinstance(value, nested_tensor_type()):
        raise TypeError("position gradients require a real Tensor or public nested tensor")
    flags = [_position_requires_grad(value.values(), torch)]
    flags.extend(_position_requires_grad(row, torch) for row in value.unbind(0))
    return any(flags)


def _position_is_contiguous(value, torch):
    method = getattr(value, "is_contiguous", None)
    if callable(method):
        return bool(method())
    import jittor as jt
    if not isinstance(value, jt.Var):
        raise TypeError("position layout requires a real Tensor or native Var")
    return bool(torch.Tensor.is_contiguous(value))


def _position_stride(value, torch):
    method = getattr(value, "stride", None)
    if callable(method):
        return tuple(method())
    import jittor as jt
    if not isinstance(value, jt.Var):
        raise TypeError("position strides require a real Tensor or native Var")
    return tuple(torch.Tensor.stride(value))


_TQ_LINKED_LIST_SOURCE_SHA = "48de935ebfbbd92f21fc48a60e8f884cd7cf85301781738d1b8efa9a8454696e"


def _normalize_tq_cpu_input_offsets(ids, rows, torch):
    """Rebuild only proven CPU TQ token metadata, preserving all token values."""
    values, original_offsets = ids.values(), ids.offsets()
    if original_offsets.device == values.device:
        return ids
    from jittor.compat.torch import nested_tensor_type
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    shape = ids.shape
    if (not isinstance(ids, nested_tensor_type()) or str(values.device) != "cpu"
            or str(ids.device) != "cpu" or ids.lengths() is not None
            or ids.dim() != 2 or len(shape) != 2 or type(shape[0]) is not int
            or shape[0] != len(rows) or not _ragged_dimension(shape[1], torch)
            or values.dim() != 1 or values.dtype not in integer_dtypes
            or ids.dtype != values.dtype or _position_requires_grad(ids, torch) is not False
            or not _position_is_contiguous(values, torch)
            or not _position_is_dense(original_offsets, torch)
            or original_offsets.dim() != 1 or original_offsets.dtype != torch.int64
            or _position_requires_grad(original_offsets, torch) is not False):
        raise ValueError("jagged CPU transport requires canonical integer token metadata without lengths")
    offsets = original_offsets.detach().cpu().tolist()
    if (len(offsets) != len(rows) + 1 or len(offsets) < 2
            or any(type(value) is not int for value in offsets)
            or offsets[0] != 0 or any(a > b for a, b in zip(offsets, offsets[1:]))
            or offsets[-1] != values.shape[0]):
        raise ValueError("jagged CPU transport offsets do not match actual token values")
    dtype = None
    for index, row in enumerate(rows):
        if (not _position_is_dense(row, torch) or _position_is_nested(row, torch)
                or row.dim() != 2 or row.shape[0] != 4
                or row.shape[1] != offsets[index + 1] - offsets[index]
                or str(row.device) != "cpu" or row.dtype not in integer_dtypes
                or _position_requires_grad(row, torch) is not False):
            raise ValueError("jagged CPU transport positions must preserve real integer [4, token_length] rows")
        if dtype is None:
            dtype = row.dtype
        elif row.dtype != dtype:
            raise ValueError("jagged CPU transport rows require one actual integer dtype")
    # Factory explicitly places only metadata on CPU; original offsets/values,
    # old ids and all position rows remain untouched. No global backend change.
    normalized_offsets = torch.tensor(offsets, dtype=torch.int64, device="cpu")
    if (str(normalized_offsets.device) != "cpu" or normalized_offsets.dtype != torch.int64
            or normalized_offsets.dim() != 1
            or _position_requires_grad(normalized_offsets, torch) is not False
            or normalized_offsets.detach().cpu().tolist() != offsets):
        raise ValueError("jagged CPU offset construction changed the original metadata")
    replacement = torch.nested.nested_tensor_from_jagged(
        values, offsets=normalized_offsets, lengths=None, jagged_dim=1)
    new_shape = replacement.shape
    if (not _position_is_nested(replacement, torch) or replacement.dim() != 2
            or len(new_shape) != 2 or type(new_shape[0]) is not int
            or new_shape[0] != len(rows) or not _ragged_dimension(new_shape[1], torch)
            or replacement.dtype != ids.dtype or str(replacement.device) != "cpu"
            or _position_requires_grad(replacement, torch) is not False
            or replacement.lengths() is not None
            or _offset_list(replacement) != offsets
            or _position_storage_pointer(replacement.values(), torch) != _position_storage_pointer(values, torch)
            or _position_storage_pointer(replacement.offsets(), torch) != _position_storage_pointer(normalized_offsets, torch)):
        raise ValueError("jagged CPU input reconstruction changed its values or token metadata")
    return replacement


def _rebuild_tq_position_rows(data, positions, torch):
    """Reconstruct only proven four-channel TQ list transport, without mutation."""
    from tensordict.utils import LinkedList
    require_version("tensordict", frozenset(("0.10.0",)))
    module = sys.modules.get("tensordict.utils")
    if (not isinstance(module, types.ModuleType)
            or vars(module).get("LinkedList") is not LinkedList
            or LinkedList.__module__ != "tensordict.utils"
            or LinkedList.__qualname__ != "LinkedList"
            or type(positions) is not LinkedList
            or LinkedList.__iter__ is not list.__iter__
            or LinkedList.__getitem__ is not list.__getitem__
            or LinkedList.__len__ is not list.__len__):
        raise UnsupportedAdapterVersion("unsupported TQ position-list transport owner")
    try:
        source = inspect.getsource(LinkedList)
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion("TQ LinkedList source is required") from error
    if hashlib.sha256(source.encode()).hexdigest() != _TQ_LINKED_LIST_SOURCE_SHA:
        raise UnsupportedAdapterVersion("TQ LinkedList source changed")
    rows = list(positions)  # Original list protocol; no linked writeback method.
    if not rows or "input_ids" not in data.keys():
        raise ValueError("TQ multi-axis positions require nonempty rows and input_ids")
    ids = data["input_ids"]
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if (not _position_is_nested(ids, torch) or ids.dim() != 2 or ids.dtype not in integer_dtypes
            or _position_requires_grad(ids, torch) is not False):
        raise ValueError("TQ positions require integer no-grad rank-two nested input_ids")
    ids = _normalize_tq_cpu_input_offsets(ids, rows, torch)
    offsets = _offset_list(ids)
    _contiguous_lengths(ids, offsets)
    id_values, id_shape = ids.values(), ids.shape
    if (len(rows) != len(offsets) - 1 or len(id_shape) != 2
            or type(id_shape[0]) is not int or id_shape[0] != len(rows)
            or not _ragged_dimension(id_shape[1], torch)
            or id_values.dim() != 1 or id_values.shape[0] != offsets[-1]
            or id_values.dtype != ids.dtype or _position_requires_grad(id_values, torch) is not False
            or not _position_is_contiguous(id_values, torch)):
        raise ValueError("TQ position row count differs from the real input token contract")
    dtype = None
    for index, row in enumerate(rows):
        if (not _position_is_dense(row, torch) or _position_is_nested(row, torch) or row.dim() != 2
                or row.shape[0] != 4 or row.shape[1] != offsets[index + 1] - offsets[index]
                or row.dtype not in integer_dtypes or _position_requires_grad(row, torch) is not False
                or row.device != ids.device):
            raise ValueError("TQ positions require unchanged integer [4, token_length] rows")
        if dtype is None:
            dtype = row.dtype
        elif row.dtype != dtype:
            raise ValueError("TQ position rows must share their real integer dtype")
    values = torch.cat(rows, dim=1)
    replacement = torch.nested.nested_tensor_from_jagged(
        values, offsets=ids.offsets(), lengths=ids.lengths(), jagged_dim=2)
    shape = replacement.shape
    if (not _position_is_nested(replacement, torch) or replacement.dim() != 3 or len(shape) != 3
            or type(shape[0]) is not int or shape[0] != len(rows)
            or type(shape[1]) is not int or shape[1] != 4
            or not _ragged_dimension(shape[2], torch)
            or replacement.dtype != dtype or replacement.device != ids.device
            or _position_requires_grad(replacement, torch) is not False
            or _position_storage_pointer(replacement.values(), torch) != _position_storage_pointer(values, torch)
            or _position_storage_pointer(replacement.offsets(), torch) != _position_storage_pointer(ids.offsets(), torch)):
        raise ValueError("public TQ position reconstruction changed buffers or the token axis")
    return replacement, ids


def _validate_positions(data, torch):
    """Validate normal layout; reconstruct only proven four-axis TD transport loss.

    The narrow stale public shape is (B, ragged, packed_T), with unchanged
    integer values (4, packed_T) and full token offsets independently confirmed
    by input_ids. Replacement is a new public nested view; the old object and
    buffers are never mutated. This is not a generic axis-guessing repair.
    """
    if "position_ids" not in data.keys():
        return
    positions = data["position_ids"]
    if isinstance(positions, list):
        replacement, ids = _rebuild_tq_position_rows(data, positions, torch)
        # Construct and validate both fields before any TD commit. A metadata
        # factory/validation failure cannot partially replace the input ids.
        _validate_positions({"position_ids": replacement, "input_ids": ids}, torch)
        if ids is not data["input_ids"]:
            data["input_ids"] = ids
        data["position_ids"] = replacement
        return
    if not _position_is_nested(positions, torch) or positions.dim() != 3:
        return
    values = positions.values()
    offsets = _offset_list(positions)
    shape = positions.shape
    if (values.dim() != 2 or len(shape) != 3 or type(shape[0]) is not int
            or shape[0] != len(offsets) - 1 or offsets[-1] != values.shape[1]):
        raise ValueError("multi-axis positions require public jagged_dim=2 with consistent shape/values/offsets")
    _contiguous_lengths(positions, offsets)
    normal = (type(shape[1]) is int and shape[1] == values.shape[0]
              and _ragged_dimension(shape[2], torch))
    if normal:
        if "input_ids" in data.keys() and _position_is_nested(data["input_ids"], torch):
            ids = data["input_ids"]
            if ids.dim() != 2:
                raise ValueError("jagged position token offsets differ from input_ids")
            candidate_ids = ids
            if ids.offsets().device != ids.values().device:
                # The original CPU minibatch indexer rebuilds 1-D token fields
                # through as_nested_tensor, whose offset factory is ambient.
                # Positions already passed their own strict placement/layout
                # checks above. Reuse the proven CPU token-only reconstruction
                # and commit only after the complete token contract matches.
                candidate_ids = _normalize_tq_cpu_input_offsets(ids, positions.unbind(0), torch)
            if _offset_list(candidate_ids) != offsets:
                raise ValueError("jagged position token offsets differ from input_ids")
            if candidate_ids is not ids:
                data["input_ids"] = candidate_ids
        return
    # Known TensorDict consolidated-pickle reconstruction defaults to axis 1.
    # Packed positions still have four fixed axes and packed_T tokens. A wrong
    # original axis-1 constructor (e.g. values[8,38], offsets end=8) fails above.
    if (not _ragged_dimension(shape[1], torch) or type(shape[2]) is not int
            or shape[2] != values.shape[1] or values.shape[0] != 4):
        raise ValueError("multi-axis positions require public jagged_dim=2; unsupported stale public shape")
    integer_dtypes = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
    if (positions.dtype not in integer_dtypes or values.dtype != positions.dtype
            or _position_requires_grad(positions, torch) is not False or _position_requires_grad(values, torch) is not False
            or not _position_is_contiguous(values, torch)):
        raise ValueError("jagged stale positions require contiguous integer values without gradients")
    if "input_ids" not in data.keys():
        raise ValueError("jagged stale positions require full input_ids token-offset contract")
    ids = data["input_ids"]
    if not _position_is_nested(ids, torch) or ids.dim() != 2:
        raise ValueError("jagged stale positions require nested rank-two input_ids")
    id_values, id_shape = ids.values(), ids.shape
    if (id_values.dim() != 1 or len(id_shape) != 2 or type(id_shape[0]) is not int
            or id_shape[0] != shape[0] or not _ragged_dimension(id_shape[1], torch)
            or _offset_list(ids) != offsets or id_values.shape[0] != offsets[-1]
            or ids.dtype not in integer_dtypes or id_values.dtype != ids.dtype
            or _position_requires_grad(ids, torch) is not False or _position_requires_grad(id_values, torch) is not False
            or ids.device != positions.device or not _position_is_contiguous(id_values, torch)):
        raise ValueError("jagged stale position token contract differs from input_ids")
    _contiguous_lengths(ids, offsets)
    replacement = torch.nested.nested_tensor_from_jagged(
        values, offsets=positions.offsets(), lengths=positions.lengths(), jagged_dim=2)
    # A bad public implementation must fail before changing the downstream TD.
    new_shape = replacement.shape
    if (replacement.device != positions.device or replacement.dtype != positions.dtype
            or _position_requires_grad(replacement, torch) is not False or replacement.dim() != 3
            or type(new_shape[0]) is not int or new_shape[0] != shape[0]
            or type(new_shape[1]) is not int or new_shape[1] != 4
            or not _ragged_dimension(new_shape[2], torch)
            or _position_storage_pointer(replacement.values(), torch) != _position_storage_pointer(values, torch)
            or _position_storage_pointer(replacement.offsets(), torch) != _position_storage_pointer(positions.offsets(), torch)):
        raise ValueError("jagged public reconstruction did not preserve the validated buffers and layout")
    data["position_ids"] = replacement


class _Rewrite(ast.NodeTransformer):
    def __init__(self, name):
        self.name = name
        self.calls = 0
        self.assignments = 0

    def visit_Call(self, node):
        self.generic_visit(node)
        spelling = ast.unparse(node.func)
        if (self.name == "nested_tensor_from_tensor_list"
                and spelling == "torch.nested.nested_tensor_from_jagged"):
            if any(keyword.arg == "jagged_dim" for keyword in node.keywords):
                raise UnsupportedAdapterVersion("upstream jagged_dim already specified")
            node.keywords.append(ast.keyword(arg="jagged_dim", value=ast.Name(id="ragged_idx", ctx=ast.Load())))
            # The pinned Jittor frontend exposes this public compatibility
            # spelling. Keep the native Torch/oracle call signature unchanged.
            alias = ast.parse("{'ragged_idx': ragged_idx} if callable(getattr(torch, 'compat_report_torch_api_version', None)) else {}", mode="eval").body
            node.keywords.append(ast.keyword(arg=None, value=alias))
            self.calls += 1
        elif (self.name == "left_right_2_no_padding"
              and spelling == "torch.nested.as_nested_tensor"):
            expected = ast.parse("torch.nested.as_nested_tensor(position_ids_list, layout=torch.jagged)", mode="eval").body
            if ast.dump(node) != ast.dump(expected):
                raise UnsupportedAdapterVersion("position constructor expression changed")
            node = ast.copy_location(ast.parse(
                "tu.nested_tensor_from_tensor_list(position_ids_list, ragged_idx=position_ids_list[0].dim())",
                mode="eval").body, node)
            self.calls += 1
        return node

    def visit_Assign(self, node):
        if self.name == "nested_tensor_from_tensor_list":
            expected = ast.parse("nested_tensor._ragged_idx = ragged_idx").body[0]
            if ast.dump(node) == ast.dump(expected):
                self.assignments += 1
                return None
        return self.generic_visit(node)


def _clone(original):
    if not isinstance(original, types.FunctionType) or original.__closure__:
        raise UnsupportedAdapterVersion("jagged helper must be an unmodified module-level function")
    try:
        lines, start = inspect.getsourcelines(original)
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion("jagged helper source is required") from error
    source = "".join(lines)
    name = original.__name__
    if hashlib.sha256(source.encode()).hexdigest() != FUNCTION_SHA256[name]:
        raise UnsupportedAdapterVersion("jagged helper source SHA256 changed: " + name)
    tree = ast.parse(source)
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or tree.body[0].name != name or tree.body[0].decorator_list):
        raise UnsupportedAdapterVersion("jagged helper definition changed")
    function = tree.body[0]
    if name == "maybe_fix_3d_position_ids":
        assignments = [node for node in ast.walk(function)
                       if isinstance(node, ast.Assign) and ast.dump(node) ==
                       ast.dump(ast.parse('data["position_ids"]._ragged_idx = 2').body[0])]
        if len(assignments) != 1:
            raise UnsupportedAdapterVersion("position workaround assignment count changed")
        function.body = ast.parse("_jittor_validate_positions(data, torch)").body
    else:
        rewrite = _Rewrite(name)
        rewrite.visit(function)
        expected = (1, 1) if name == "nested_tensor_from_tensor_list" else (1, 0)
        if (rewrite.calls, rewrite.assignments) != expected:
            raise UnsupportedAdapterVersion("jagged constructor rewrite count changed")
    # Do not reevaluate upstream annotations/default objects during cloning.
    function.returns = None
    for argument in (list(function.args.posonlyargs) + function.args.args
                     + function.args.kwonlyargs + [function.args.vararg, function.args.kwarg]):
        if argument is not None:
            argument.annotation = None
    function.args.defaults = [ast.Constant(None) for _ in function.args.defaults]
    function.args.kw_defaults = [None if item is None else ast.Constant(None)
                                for item in function.args.kw_defaults]
    ast.fix_missing_locations(function)
    ast.increment_lineno(function, start - 1)
    factory = ast.parse("def _jittor_jagged_factory(_jittor_validate_positions):\n    pass\n")
    factory.body[0].body = [function, ast.Return(ast.Name(id=name, ctx=ast.Load()))]
    compiled = compile(ast.fix_missing_locations(factory), original.__code__.co_filename, "exec")
    code = next(item for item in compiled.co_consts if isinstance(item, types.CodeType))
    replacement = types.FunctionType(code, original.__globals__)(_validate_positions)
    replacement.__defaults__ = original.__defaults__
    replacement.__kwdefaults__ = original.__kwdefaults__
    update_wrapper(replacement, original)
    replacement._jittor_verl_original = original
    replacement._jittor_verl_jagged_positions = POLICY
    return replacement


def prepare(module):
    """Return fully validated (name, current, replacement) plans; no mutation/JT import."""
    if not enabled():
        raise UnsupportedAdapterVersion("jagged positions policy requires explicit opt-in")
    require_version("verl", SUPPORTED_VERSIONS)
    if module.__name__ not in MODULE_SHA256 or sys.modules.get(module.__name__) is not module:
        raise UnsupportedAdapterVersion("unexpected jagged-position module ownership")
    try:
        filename = inspect.getsourcefile(module)
        content = Path(filename).read_bytes() if filename else b""
    except (OSError, TypeError) as error:
        raise UnsupportedAdapterVersion("jagged-position module source is required") from error
    if hashlib.sha256(content).hexdigest() != MODULE_SHA256[module.__name__]:
        raise UnsupportedAdapterVersion("jagged-position module source SHA256 changed")
    if module.__name__ == TU_MODULE:
        names = ("nested_tensor_from_tensor_list", "maybe_fix_3d_position_ids")
    else:
        helper = vars(module).get("tu")
        if (not isinstance(helper, types.ModuleType)
                or helper is not sys.modules.get(TU_MODULE) or prepare(helper)):
            raise UnsupportedAdapterVersion("corrected TensorDict helper must precede padding patch")
        names = ("left_right_2_no_padding",)
    plans = []
    for name in names:
        current = vars(module).get(name)
        if (not isinstance(current, types.FunctionType) or current.__module__ != module.__name__
                or current.__globals__ is not vars(module) or current.__name__ != name):
            raise UnsupportedAdapterVersion("jagged helper ownership changed: " + name)
        if getattr(current, "_jittor_verl_jagged_positions", None) == POLICY:
            original = getattr(current, "_jittor_verl_original", None)
            if (not isinstance(original, types.FunctionType) or original.__module__ != module.__name__
                    or original.__globals__ is not vars(module) or original.__name__ != name):
                raise UnsupportedAdapterVersion("original jagged helper ownership changed: " + name)
            expected = _clone(original)
            if (current.__code__ != expected.__code__ or current.__defaults__ != expected.__defaults__
                    or tuple(cell.cell_contents for cell in (current.__closure__ or ())) !=
                    tuple(cell.cell_contents for cell in (expected.__closure__ or ()))):
                raise UnsupportedAdapterVersion("owned jagged replacement changed: " + name)
        else:
            plans.append((name, current, _clone(current)))
    return plans


@required_patch
def patch_module(module):
    if not enabled():
        return False
    plans = prepare(module)
    for name, original, replacement in plans:
        replace(module, name, replacement, original)
        replace_bound_aliases("verl", name, original, replacement)
    return bool(plans)


@required_patch
def patch_root(module):
    if not enabled():
        return False
    if module.__name__ != "verl" or sys.modules.get("verl") is not module:
        raise UnsupportedAdapterVersion("unexpected verl root ownership")
    require_version("verl", SUPPORTED_VERSIONS)
    helper = sys.modules.get(TU_MODULE)
    if not isinstance(helper, types.ModuleType):
        raise UnsupportedAdapterVersion("verl root did not load its TensorDict helper")
    return patch_module(helper)


def register(register_module_patch):
    # The helper loads inside verl root before root __version__ exists. Apply
    # only after root completion; never substitute distribution metadata.
    if enabled():
        register_module_patch("verl", patch_root)
        register_module_patch(PADDING_MODULE, patch_module)
