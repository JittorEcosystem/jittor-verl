"""Source-pinned verl Ray worker device selection after early frontend init.

The frontend initializes CUDA before Ray constructs the actor. CUDA therefore
keeps the CLI startup visibility; Ray's later per-actor environment is not a new
CUDA enumeration. Select the real assigned GPU in that existing enumeration.
"""
import ast
import __future__
import copy
import functools
import hashlib
import os
from pathlib import Path
import types
import weakref

from ._common import UnsupportedAdapterVersion, require_version, required_patch

MODULE = 'verl.single_controller.base.worker'
SOURCE_SHA = '385af797001667d4b812db85dac709b7150dd21243ec8493c5f92210f6d795df'
FLAG = 'JITTOR_VERL_RAY_CUDA_CONTEXT'
STARTUP_MASK = 'JITTOR_VERL_RAY_CUDA_STARTUP_MASK'
_INSTALLED = weakref.WeakKeyDictionary()
_ASSIGNMENT_KEY = '_jittor_verl_actual_ray_cuda_assignment'


def resolve_visible_uuid(startup_mask, startup_uuids, actor_mask, current_uuids, ray_id):
    """Resolve a real observed UUID; never assume a Ray ID's numeric namespace."""
    tokens = startup_mask.split(',') if isinstance(startup_mask, str) else []
    if not tokens or not all(tokens) or len(set(tokens)) != len(tokens):
        raise ValueError('distinct explicit startup CUDA selectors are required')
    if len(tokens) != len(startup_uuids) or len(set(startup_uuids)) != len(tokens):
        raise ValueError('startup selectors and actual UUID inventory disagree')
    if len(set(current_uuids)) != len(current_uuids) or not set(current_uuids) <= set(startup_uuids):
        raise RuntimeError('current CUDA inventory contains an unallocated or duplicated UUID')
    actor_tokens = actor_mask.split(',') if isinstance(actor_mask, str) else []
    if len(actor_tokens) == 1 and actor_tokens[0] in tokens:
        target = startup_uuids[tokens.index(actor_tokens[0])]
        route = 'Ray actor visibility matched observed startup selector/UUID'
    else:
        # ID may name a startup selector or a local ordinal. Accept only when
        # the actual UUID possibilities agree; ambiguity is an explicit error.
        raw = str(ray_id)
        candidates = set()
        if raw in tokens:
            candidates.add(startup_uuids[tokens.index(raw)])
        if raw.isdecimal() and int(raw) < len(startup_uuids):
            candidates.add(startup_uuids[int(raw)])
        if len(candidates) != 1:
            raise RuntimeError('Ray GPU ID/visibility does not identify a unique observed UUID')
        target = candidates.pop()
        route = 'unambiguous observed UUID across Ray selector/ordinal interpretations'
    if target not in current_uuids:
        raise RuntimeError('assigned GPU UUID is absent from current CUDA enumeration')
    return dict(index=current_uuids.index(target), UUID=target,
                visible_selector=tokens[startup_uuids.index(target)], route=route)


def normalized_visible_mask(startup_mask, startup_uuids, current_uuids):
    """Express the already-initialized real CUDA enumeration in startup selectors.

    Ray narrows an environment variable after an eager frontend has initialized
    CUDA. A later NCCL bootstrap must see the actual enumeration, not reinterpret
    that later variable as if CUDA had reinitialized. No new device is exposed:
    every UUID must have been in this process's original Slurm allocation.
    """
    tokens = startup_mask.split(',') if isinstance(startup_mask, str) else []
    if (not tokens or not all(tokens) or len(set(tokens)) != len(tokens)
            or len(tokens) != len(startup_uuids)
            or len(set(startup_uuids)) != len(startup_uuids)
            or not current_uuids or len(set(current_uuids)) != len(current_uuids)
            or not set(current_uuids) <= set(startup_uuids)):
        raise ValueError('actual CUDA enumeration must map uniquely to allocated startup selectors')
    selectors = dict(zip(startup_uuids, tokens))
    return ','.join(selectors[value] for value in current_uuids)


def _assignment():
    import json
    import ray
    from .cuda_evidence import visible_cuda_devices
    assigned = ray.get_runtime_context().get_accelerator_ids().get('GPU', [])
    if not assigned:
        return None
    if len(assigned) != 1:
        raise NotImplementedError('one assigned GPU per GRPO worker is required')
    startup = os.environ.get(STARTUP_MASK)
    allowed = json.loads(os.environ['JITTOR_VERL_RAY_CUDA_STARTUP_UUIDS'])
    inventory = visible_cuda_devices()
    current = [row['GPU_UUID'] for row in inventory]
    resolved = resolve_visible_uuid(startup, allowed, os.environ.get('CUDA_VISIBLE_DEVICES'), current, assigned[0])
    return dict(resolved, assigned_Ray_GPU_ID=assigned[0], assigned_Ray_GPU_ID_type=type(assigned[0]).__name__, startup_CUDA_VISIBLE_DEVICES=startup,
                startup_GPU_UUIDs=allowed, actor_CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                actual_driver_visible_devices=inventory)


def assigned_visible_selector(worker):
    """Select a replica from the original observed assignment, not a renamed ID."""
    import ray
    import torch
    from .cuda_evidence import visible_cuda_devices
    result = vars(worker).get(_ASSIGNMENT_KEY)
    if not isinstance(result, dict) or result.get('pid') != os.getpid():
        raise RuntimeError('replica placement requires this original Worker CUDA assignment')
    assigned = ray.get_runtime_context().get_accelerator_ids().get('GPU', [])
    if assigned != [result['assigned_Ray_GPU_ID']]:
        raise RuntimeError('Ray GPU assignment changed after original Worker setup')
    inventory = visible_cuda_devices()
    if inventory != result['actual_driver_visible_devices']:
        raise RuntimeError('real CUDA enumeration changed after original Worker setup')
    index = torch.cuda.current_device()
    if index != result['index'] or inventory[index]['GPU_UUID'] != result['UUID']:
        raise RuntimeError('rollout worker current device differs from its actual assigned UUID')
    return result['visible_selector']


def verify_worker_contexts():
    """Before NCCL, require both real rank UUIDs in this run's allocation."""
    if os.environ.get(FLAG) != '1' or 'RANK' not in os.environ:
        return
    import json
    import time
    import torch
    from .cuda_evidence import tensor_cuda_evidence
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if world != 2 or rank not in (0, 1):
        raise NotImplementedError('representative CUDA GRPO context contract requires two ranks')
    root = Path(os.environ['JITTOR_VERL_RAY_CUDA_CONTEXT_DIR'])
    deadline = time.monotonic() + 1800
    while not all((root / ('rank' + str(r) + '.json')).is_file() for r in (0, 1)):
        if time.monotonic() >= deadline:
            raise TimeoutError('the other actual CUDA worker context was not published')
        time.sleep(0.1)
    rows = [json.loads((root / ('rank' + str(r) + '.json')).read_text()) for r in (0, 1)]
    allowed = set(json.loads(os.environ['JITTOR_VERL_RAY_CUDA_STARTUP_UUIDS']))
    if ({row['rank'] for row in rows} != {0, 1}
            or len({row['CUDA']['GPU_UUID'] for row in rows}) != 2
            or not {row['CUDA']['GPU_UUID'] for row in rows} <= allowed):
        raise RuntimeError('NCCL requires two distinct real allocated GPU UUIDs')
    own = rows[rank]
    if own['pid'] != os.getpid():
        raise RuntimeError('stale or foreign CUDA context record')
    marker = torch.empty((1,), device=torch.device('cuda', torch.cuda.current_device()))
    actual = tensor_cuda_evidence(marker)
    if actual['GPU_UUID'] != own['CUDA']['GPU_UUID']:
        raise RuntimeError('actual CUDA device changed before NCCL initialization')


def _code_contract(code):
    constants = tuple(_code_contract(value) if isinstance(value, types.CodeType) else value
                      for value in code.co_consts)
    return (code.co_code, constants, code.co_names, code.co_varnames, code.co_freevars,
            code.co_cellvars, code.co_argcount, code.co_kwonlyargcount,
            getattr(code, 'co_posonlyargcount', 0), code.co_flags,
            getattr(code, 'co_exceptiontable', b''))


def patch_worker(module):
    if os.environ.get(FLAG) != '1':
        return False
    require_version('verl', frozenset(('0.9.1',)))
    path = Path(module.__file__)
    source = path.read_text()
    if module.__name__ != MODULE or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
        raise UnsupportedAdapterVersion('verl Ray CUDA Worker source changed')
    owner = module.Worker
    name = '_setup_env_cuda_visible_devices'
    original = vars(owner)[name]
    known = _INSTALLED.get(owner)
    if known is not None and original is known:
        return False
    if (not isinstance(original, types.FunctionType) or original.__globals__ is not vars(module)
            or original.__module__ != MODULE or original.__closure__ or hasattr(original, '__wrapped__')):
        raise UnsupportedAdapterVersion('verl Ray CUDA Worker owner changed')
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Worker')
    method = copy.deepcopy(next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name))
    if method.decorator_list or method.args.defaults or method.args.kw_defaults:
        raise UnsupportedAdapterVersion('verl Ray CUDA Worker signature changed')
    # Compile the unchanged complete module without executing it. A method's
    # bytecode includes class private-name mangling, so compiling it outside
    # its original class is not the same runtime contract.
    compiled = compile(source, str(path), 'exec', dont_inherit=True)
    cls_code = next(value for value in compiled.co_consts
                    if isinstance(value, types.CodeType) and value.co_name == 'Worker')
    expected_code = next(value for value in cls_code.co_consts
                         if isinstance(value, types.CodeType) and value.co_name == name)
    if _code_contract(original.__code__) != _code_contract(expected_code):
        raise UnsupportedAdapterVersion('verl Ray CUDA Worker runtime code changed')

    @functools.wraps(original)
    def setup(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        import json
        import torch
        assignment = _assignment()
        if assignment is None:
            return result
        index = assignment['index']
        effective_mask = normalized_visible_mask(assignment['startup_CUDA_VISIBLE_DEVICES'],
            assignment['startup_GPU_UUIDs'],
            [row['GPU_UUID'] for row in assignment['actual_driver_visible_devices']])
        os.environ['CUDA_VISIBLE_DEVICES'] = effective_mask
        from .cuda_evidence import visible_cuda_devices
        if visible_cuda_devices() != assignment['actual_driver_visible_devices']:
            raise RuntimeError('visibility normalization changed the actual CUDA enumeration')
        torch.cuda.set_device(index)
        os.environ['LOCAL_RANK'] = str(index)
        if torch.cuda.current_device() != index:
            raise RuntimeError('CUDA worker device selection readback mismatch')
        from .cuda_evidence import tensor_cuda_evidence, write_execution_evidence
        marker = torch.empty((1,), device=torch.device('cuda', index))
        evidence = tensor_cuda_evidence(marker)
        if evidence['pointer_device_ordinal'] != index or evidence['GPU_UUID'] != assignment['UUID']:
            raise RuntimeError('CUDA pointer does not match the actual assigned GPU UUID')
        row = dict(assignment, rank=int(os.environ['RANK']), pid=os.getpid(), CUDA=evidence,
                   effective_CUDA_VISIBLE_DEVICES=effective_mask,
                   visibility_normalization='original startup selectors in the actual frozen driver UUID order')
        if _ASSIGNMENT_KEY in vars(self):
            raise RuntimeError('original Worker already has CUDA assignment metadata')
        setattr(self, _ASSIGNMENT_KEY, row)
        root = Path(os.environ['JITTOR_VERL_RAY_CUDA_CONTEXT_DIR'])
        if not root.is_absolute():
            raise ValueError('an absolute per-run CUDA context directory is required')
        root.mkdir(parents=True, exist_ok=True)
        temp = root / ('rank' + str(row['rank']) + '-pid' + str(os.getpid()) + '.tmp')
        temp.write_text(json.dumps(row) + '\n')
        os.replace(temp, root / ('rank' + str(row['rank']) + '.json'))
        write_execution_evidence('ray-cuda-context', row)
        return result


    from jittor.compat.module_patcher import patch_method
    patch_method(owner, name, setup, expected=original)
    _INSTALLED[owner] = setup
    return True


def register(register_module_patch):
    if os.environ.get(FLAG) == '1':
        register_module_patch(MODULE, required_patch(patch_worker))
