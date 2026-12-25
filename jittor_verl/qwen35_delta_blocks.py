"""Opt-in 64-token Qwen3.5 recurrence for the verified packed verl call only."""
import ast
from functools import lru_cache, wraps
from hashlib import sha256
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

from ._common import replace, required_patch, UnsupportedAdapterVersion

MODULE = 'verl.models.transformers.qwen3_5'
ORIGINAL = 'transformers.models.qwen3_5.modeling_qwen3_5'
HF_SHA = 'd67880b98f47d55a9d40679c901a740aa0618b97458824cab2abe9a1f7861be6'
VERL_SHA = 'a6abf55ac6dd846e2d8691d75eab09ef95885394ac84d532185f2ca78dacb99f'
FLAGS = {"acl": "JITTOR_VERL_NPU_DELTA_SERIES", "cuda": "JITTOR_VERL_CUDA_DELTA_BLOCKS"}


def _enabled():
    flag = FLAGS.get(os.environ.get("JT_BACKEND"))
    return flag is not None and os.environ.get(flag) == "1"


@lru_cache(maxsize=4)
def _parts(device, dtype):
    import torch
    masks = []
    for half in (1, 2, 4, 8, 16, 32):
        data = [[float((r // half) % 2 == 1 and (r // half) == (c // half) + 1)
                 for c in range(64)] for r in range(64)]
        masks.append(torch.tensor(data, device=device, dtype=dtype))
    return torch.eye(64, device=device, dtype=dtype), tuple(masks)


def _series(a):
    # Assemble inverses of successively larger triangular diagonal blocks.
    # The new bottom-left block is inv22 @ a21 @ inv11, with no high powers.
    if tuple(a.shape[-2:]) != (64, 64):
        raise ValueError("expected a 64 by 64 chunk")
    eye, masks = _parts(a.device, a.dtype)
    total = a * masks[0]
    for mask in masks[1:]:
        inv = total + eye
        total = total + (inv @ (a * mask)) @ inv
    return total


@lru_cache(maxsize=1)
def _specialize(fn):
    if not inspect.isfunction(fn) or fn.__name__ != 'torch_chunk_gated_delta_rule' or fn.__module__ != ORIGINAL:
        raise UnsupportedAdapterVersion('unexpected delta rule owner')
    path = Path(fn.__code__.co_filename)
    if sha256(path.read_bytes()).hexdigest() != HF_SHA or fn.__globals__.get(fn.__name__) is not fn:
        raise UnsupportedAdapterVersion('unverified delta rule')
    tree = ast.parse(inspect.getsource(fn))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise UnsupportedAdapterVersion("expected a module-level function")
    definition = tree.body[0]
    if definition.decorator_list or fn.__closure__:
        raise UnsupportedAdapterVersion("expected an undecorated delta rule")
    body = definition.body
    indices = [i for i, node in enumerate(body) if isinstance(node, ast.For)
               and ast.unparse(node.iter) == 'range(1, chunk_size)']
    if len(indices) != 1:
        raise UnsupportedAdapterVersion('unverified row recursion')
    i = indices[0]
    body[i] = ast.copy_location(ast.parse('attn = _series(attn)').body[0], body[i])
    scope = dict(fn.__globals__, _series=_series)
    exec(compile(ast.fix_missing_locations(tree), '<jittor_verl.qwen35_delta_blocks>', 'exec'), scope)
    candidate = scope[fn.__name__]

    @wraps(fn)
    def series(query, key, value, *args, **kwargs):
        if args or kwargs.get("chunk_size", 64) != 64:
            return fn(query, key, value, *args, **kwargs)
        return candidate(query, key, value, **kwargs)
    print(FLAGS[os.environ['JT_BACKEND']], 'block ready', flush=True)
    return series


@required_patch
def patch(module):
    if not _enabled():
        return False
    # The ACL Torch frontend may expose a CUDA alias for the same NPU.
    devices = ('cuda',) if os.environ['JT_BACKEND'] == 'cuda' else ('npu', 'privateuseone', 'cuda')
    name = '_packed_chunk_gated_delta_rule'
    original = getattr(module, name)
    if getattr(original, '_jittor_verl_delta_blocks', False):
        return False
    if sha256(Path(module.__file__).read_bytes()).hexdigest() != VERL_SHA:
        raise UnsupportedAdapterVersion('unverified verl Qwen3.5 module')

    @wraps(original)
    def packed(self, query, key, value, g, beta, cu_seqlens, cu_seqlens_cpu, cp_context=None):
        fn = self.chunk_gated_delta_rule
        if (cp_context is None and query.device.type in devices
                and getattr(fn, '__module__', None) == ORIGINAL
                and getattr(fn, '__name__', None) == 'torch_chunk_gated_delta_rule'):
            self = SimpleNamespace(chunk_gated_delta_rule=_specialize(fn))
        return original(self, query, key, value, g, beta, cu_seqlens, cu_seqlens_cpu, cp_context)
    packed._jittor_verl_delta_blocks = True
    replace(module, name, packed, original)
    return True


def register(register_module_patch):
    if _enabled():
        register_module_patch(MODULE, patch)
