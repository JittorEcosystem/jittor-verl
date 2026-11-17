"""Affected position metadata check in the normal driver, without model weights."""
import hashlib
import json
import os
from pathlib import Path
import time


def run_probe(path):
    import numpy as np
    import torch
    import jittor as jt
    import transformers.models.qwen3_vl.modeling_qwen3_vl as hf
    import verl.experimental.agent_loop.agent_loop as agent
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
    from jittor_verl import rope_position_indices as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    from jittor_verl.jagged_loss_mask import _code_contract
    out = Path(path)
    if out.exists():
        raise ValueError('position check needs a fresh report path')
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(pid=os.getpid(), started=time.time(), passed=False,
                  scope='original HF get_rope_index integer metadata on actual CUDA, and exact AgentLoop tuple-index expression on explicit CPU/CUDA; no whole AgentLoop/model/optimizer credit',
                  same_driver_original_main_follows=True, source_contracts={}, records=[])
    def save():
        temporary = out.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2) + chr(10)); temporary.replace(out)
    save()
    for module in (hf, agent):
        package, version, digest, owner_name, name, defaults, expression, index = bridge.SPECS[module.__name__]
        raw = Path(module.__file__).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError('position check actual source pin differs')
        method = getattr(getattr(module, owner_name), name)
        original = getattr(method, '__wrapped__', None)
        if original is None or method.__globals__ is not vars(module):
            raise RuntimeError('normal position consumer hook was not installed')
        expected = bridge._prepare(original, raw, module.__file__, owner_name, name, expression, index)
        if (_code_contract(method.__code__) != _code_contract(expected.__code__)
                or tuple(c.cell_contents for c in (method.__closure__ or ())) != (bridge._boolean_positions,)):
            raise RuntimeError('normal position consumer code or closure differs')
        report['source_contracts'][module.__name__] = dict(module_SHA256=digest, normal_hook=True,
            original_globals=True, no_manual_patch=True, owner=owner_name, method=name)
    if jt.introspection.policy.runtime.backend_fallback != 'error':
        raise RuntimeError('position CUDA check requires error fallback policy')
    before = int(jt.core.backend_fallback_count())
    cuda = torch.device('cuda', torch.cuda.current_device())
    def array(value): return value.detach().cpu().numpy().copy()
    def snapshot(value, require_cuda=True):
        data = array(value)
        record = dict(shape=list(value.shape), dtype=str(value.dtype), declared_device=str(value.device),
                      SHA256=hashlib.sha256(data.tobytes(order='C')).hexdigest())
        if require_cuda: record['CUDA'] = tensor_cuda_evidence(value)
        return record
    def equal(value, expected):
        actual = array(value); target = np.asarray(expected, dtype=actual.dtype)
        if actual.shape != target.shape or not np.array_equal(actual, target):
            raise RuntimeError('position values or geometry differ from exact expected result')
        return dict(exact_equal=True, shape=list(actual.shape), dtype=str(actual.dtype),
                    actual_SHA256=hashlib.sha256(actual.tobytes(order='C')).hexdigest(),
                    expected_SHA256=hashlib.sha256(target.tobytes(order='C')).hexdigest())
    masks = [[0, 1, 1, 0, 1, 0, 1, 1], [1, 1, 0, 1, 1, 1, 1, 0]]
    ids = torch.tensor([list(range(8)), list(range(8, 16))], dtype=torch.int64, device=cuda)
    mask = torch.tensor(masks, dtype=torch.int64, device=cuda)
    kinds = torch.zeros_like(ids)
    inputs_before = [snapshot(x) for x in (ids, mask, kinds)]
    # Construct the real HF class/config, without invoking its weight constructor.
    receiver = hf.Qwen3VLModel.__new__(hf.Qwen3VLModel)
    torch.nn.Module.__init__(receiver)
    receiver.config = Qwen3VLConfig(vision_config={'spatial_merge_size': 2})
    original = hf.Qwen3VLModel.get_rope_index.__wrapped__
    observed = {'status': 'not executed'}
    try:
        original(receiver, ids, kinds, attention_mask=mask)
    except jt.JittorTypeError as error:
        if 'bool slice' not in str(error): raise
        observed = dict(status='actual original tuple-bool error reproduced', error_type=type(error).__name__, error=str(error))
    else:
        observed = dict(status='original naturally succeeded; after contract still independently checked')
    positions, deltas = receiver.get_rope_index(ids, kinds, attention_mask=mask)
    rows = []
    for row in masks:
        current = 0; values = []
        for valid in row:
            values.append(current if valid else 0)
            current += int(bool(valid))
        rows.append(values)
    expected = [rows, rows, rows]
    if positions.dtype != ids.dtype or positions.device != ids.device:
        raise RuntimeError('HF position construction changed original dtype/device')
    report['records'].append(dict(consumer='original HF get_rope_index', observed_original=observed,
        actual_input=inputs_before, result=snapshot(positions), deltas=snapshot(deltas),
        exact_position_values=equal(positions, expected), exact_deltas=equal(deltas, [[0], [0]]),
        receiver_class=type(receiver).__module__+'.'+type(receiver).__name__, model_weights_constructed=False))
    save()
    # This is the exact later AgentLoop assignment expression, not an imitation
    # of the entire worker/processor path. Its original full method is source-
    # pinned above and is exercised by the original main that follows.
    for device in (torch.device('cpu'), cuda):
        for bits in (masks[0], [1] * 8):
            valid_mask = torch.tensor(bits, dtype=torch.bool, device=device)
            valid_before = snapshot(valid_mask, device.type == 'cuda')
            target = torch.ones((1, 8), dtype=torch.long, device=device)
            coordinates = bridge._boolean_positions(valid_mask, torch)
            target[0, coordinates] = torch.arange(sum(bits), device=device)
            expected_row = []; count = 0
            for valid in bits:
                expected_row.append(count if valid else 1)
                count += int(bool(valid))
            record = dict(consumer='exact AgentLoop text_position_ids tuple assignment expression',
                declared_device=str(device), result=snapshot(target, device.type == 'cuda'),
                coordinates=snapshot(coordinates, device.type == 'cuda'),
                coordinate_dtype=str(coordinates.dtype), coordinate_device=str(coordinates.device),
                exact_values=equal(target, [expected_row]), original_mask_unchanged=valid_before == snapshot(valid_mask, device.type == 'cuda'),
                whole_AgentLoop_method_executed=False, explicit_CPU_transport_metadata=device.type == 'cpu')
            if not record['original_mask_unchanged']:
                raise RuntimeError('position integer-coordinate conversion changed the original mask')
            report['records'].append(record)
            save()
    if inputs_before != [snapshot(x) for x in (ids, mask, kinds)]:
        raise RuntimeError('HF position metadata changed original input buffers/residency')
    after = int(jt.core.backend_fallback_count())
    if before != 0 or after != 0:
        raise RuntimeError('backend fallback occurred in position check')
    report.update(fallback_before=before, fallback_after=after, passed=True, finished=time.time(),
                  original_input_buffers_unchanged=True, training_update_credit=0)
    save()
    print('JITTOR_VERL_POSITION_INDICES_PASSED ' + json.dumps({'pid':os.getpid(), 'report':str(out)}), flush=True)
    return report


def run_canonical_cpu_offsets_probe(path):
    """Real CPU canonical fields -> original Iterator -> original CUDA move."""
    import inspect
    import numpy as np
    import torch
    import jittor as jt
    from verl.utils import tensordict_utils as tu
    from jittor_verl import jagged_positions as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    from jittor_verl.jagged_loss_mask import _code_contract
    out = Path(path)
    if out.exists(): raise ValueError('canonical CPU check requires a fresh output')
    out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(pid=os.getpid(), started=time.time(), passed=False, records=[],
        scope='canonical CPU token metadata and original tu.make_iterator/index_select_tensor_dict; original mini offset.diff expression and explicit TD CUDA movement, no whole worker/model/optimizer credit',
        same_normal_driver_original_main_follows=True, training_update_credit=0)
    def save():
        temporary = out.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2) + chr(10)); temporary.replace(out)
    save()
    if hashlib.sha256(Path(tu.__file__).read_bytes()).hexdigest() != bridge.MODULE_SHA256[bridge.TU_MODULE]:
        raise RuntimeError('actual original TensorDict helper module changed')
    hook = tu.maybe_fix_3d_position_ids
    original = getattr(hook, '__wrapped__', None)
    closure = dict(zip(hook.__code__.co_freevars, (c.cell_contents for c in hook.__closure__ or ())))
    if (original is None or hook.__globals__ is not vars(tu)
            or getattr(hook, '_jittor_verl_jagged_positions', None) != bridge.POLICY
            or closure.get('_jittor_validate_positions') is not bridge._validate_positions
            or _code_contract(hook.__code__) != _code_contract(bridge._clone(original).__code__)):
        raise RuntimeError('normal original position helper/hook identity differs')
    if (getattr(tu.index_select_tensor_dict, '__wrapped__', None) is None
            or tu.index_select_tensor_dict.__globals__ is not vars(tu)):
        raise RuntimeError('normal original iterator nested field predicate adapter is missing')
    report['source_contracts'] = dict(TU_module_SHA256=bridge.MODULE_SHA256[bridge.TU_MODULE],
        original_position_helper_SHA256=bridge.FUNCTION_SHA256['maybe_fix_3d_position_ids'],
        normal_hook=True, original_globals=True, no_manual_patch=True,
        real_original_make_iterator=True, actual_original_index_selector_installed=True)
    if jt.introspection.policy.runtime.backend_fallback != 'error':
        raise RuntimeError('canonical CPU transport check requires error fallback policy')
    before_fallback = int(jt.core.backend_fallback_count())
    cuda = torch.device('cuda', torch.cuda.current_device())
    def array(value): return value.detach().cpu().numpy().copy()
    def snap(value):
        a = array(value)
        r = dict(shape=list(value.shape), dtype=str(value.dtype), device=str(value.device),
            type=type(value).__module__+'.'+type(value).__name__,
            SHA256=hashlib.sha256(a.tobytes(order='C')).hexdigest(),
            pointer=bridge._position_storage_pointer(value, torch),
            real_jittor_tensor=isinstance(value, jt.Var))
        if str(value.device).startswith('cuda'): r['CUDA'] = tensor_cuda_evidence(value)
        elif isinstance(value, jt.Var): r['public_native_location'] = str(value.location())
        return r
    def exact(value, target):
        a = array(value); b = np.asarray(target, dtype=a.dtype)
        if a.shape != b.shape or not np.array_equal(a, b):
            raise RuntimeError('canonical CPU token/position values changed')
        return dict(exact_equal=True, shape=list(a.shape), dtype=str(a.dtype),
            actual_SHA256=hashlib.sha256(a.tobytes(order='C')).hexdigest(),
            expected_SHA256=hashlib.sha256(b.tobytes(order='C')).hexdigest())
    token_rows = [[10, 11, 12], [20, 21, 22, 23]]
    position_rows = [[[1000*sample + 100*channel + token for token in range(length)]
                      for channel in range(4)] for sample, length in enumerate((3, 4))]
    cpu_ids = [torch.tensor(row, dtype=torch.int64, device='cpu') for row in token_rows]
    ids = torch.nested.as_nested_tensor(cpu_ids, layout=torch.jagged)
    positions = tu.nested_tensor_from_tensor_list(
        [torch.tensor(row, dtype=torch.int64, device='cpu') for row in position_rows], ragged_idx=2)
    data = tu.get_tensordict(tensor_dict={'input_ids': ids, 'position_ids': positions})
    if tuple(data.batch_size) != (2,): raise RuntimeError('real TensorDict wrapper lost batch shape')
    report['natural_constructor'] = dict(ids_values=snap(ids.values()), ids_offsets=snap(ids.offsets()),
        positions_values=snap(positions.values()), positions_offsets=snap(positions.offsets()))
    if ids.offsets().device == ids.values().device:
        # Explicitly label this synthetic public factory fixture rather than
        # claiming that a natural constructor reproduced the old full error.
        ids = torch.nested.nested_tensor_from_jagged(ids.values(),
            torch.tensor([0, 3, 7], dtype=torch.int64, device=cuda), jagged_dim=1)
        data['input_ids'] = ids
        report['explicit_public_original_field_layout_fixture'] = True
    else:
        report['explicit_public_original_field_layout_fixture'] = False
    sources = dict(ids_values=snap(ids.values()), ids_offsets=snap(ids.offsets()),
        positions_values=snap(positions.values()), positions_offsets=snap(positions.offsets()))
    try:
        bridge._offset_list(ids)
    except ValueError as error:
        if str(error) != 'jagged position offsets and values must share a device': raise
        report['original_field_error'] = dict(type=type(error).__name__, message=str(error))
    else:
        raise RuntimeError('the explicit original field-layout fixture did not expose its exact device mismatch')
    tu.maybe_fix_3d_position_ids(data)
    fixed_ids = data['input_ids']
    if fixed_ids is ids or data['position_ids'] is not positions or fixed_ids.values() is not ids.values():
        raise RuntimeError('canonical CPU normalization changed the preserved value/position owners')
    if (str(fixed_ids.offsets().device) != 'cpu' or not isinstance(fixed_ids.offsets(), torch.Tensor)
            or fixed_ids.offsets().diff().tolist() != [3, 4]):
        raise RuntimeError('new public CPU metadata cannot serve the original worker diff expression')
    report['initial_CPU_repair'] = dict(input_values=snap(fixed_ids.values()),
        new_offsets=snap(fixed_ids.offsets()), exact_lengths=[3, 4],
        original_token_values=exact(fixed_ids.values(), token_rows[0]+token_rows[1]),
        position_object_preserved=True, token_value_object_preserved=True)
    args = dict(mini_batch_size=1, epochs=1, seed=42, dataloader_kwargs={'shuffle': False})
    inspect.signature(tu.make_iterator).bind(data, **args)
    iterator = tu.make_iterator(data, **args)
    count = 0
    report['source_before_iterator'] = dict(ids_values=snap(data['input_ids'].values()),
        positions_values=snap(data['position_ids'].values()), position_shape=list(data['position_ids'].shape))
    def layout_predicates(field):
        v = field.values()
        return dict(shape=list(field.shape), values_shape=list(v.shape), dtype=str(field.dtype),
            values_dtype=str(v.dtype), offsets=snap(field.offsets()),
            values_stride=list(bridge._position_stride(v, torch)),
            values_contiguous=bridge._position_is_contiguous(v, torch),
            actual_nested_requires_grad=bridge._position_requires_grad(field, torch),
            actual_values_requires_grad=bridge._position_requires_grad(v, torch))
    # Observe the original public spelling before the private caller carries
    # its existing axis through the frontend's public compatibility keyword.
    ambiguous_values = torch.tensor(position_rows[1], dtype=torch.int64, device='cpu')
    ambiguous_offsets = torch.tensor([0, 4], dtype=torch.int64, device='cpu')
    ambiguous = torch.nested.nested_tensor_from_jagged(ambiguous_values, ambiguous_offsets, jagged_dim=2)
    report['original_public_ambiguous_axis'] = layout_predicates(ambiguous)
    report['original_public_ambiguous_axis']['all_values'] = exact(ambiguous.values(), position_rows[1])
    save()
    for index, mini in enumerate(iterator):
        if index >= 2: raise RuntimeError('original iterator yielded excess samples')
        before_ids, before_pos = mini['input_ids'], mini['position_ids']
        before = dict(ids_values=snap(before_ids.values()), ids_offsets=snap(before_ids.offsets()),
                      position_values=snap(before_pos.values()), position_offsets=snap(before_pos.offsets()))
        report['latest_CPU_minibatch_before_validation'] = dict(sample=index,
            positions=layout_predicates(before_pos), ids_values=snap(before_ids.values()),
            ids_offsets=snap(before_ids.offsets()), source_positions=layout_predicates(data['position_ids']))
        save()
        tu.maybe_fix_3d_position_ids(mini)
        observed_ids, observed_pos = mini['input_ids'], mini['position_ids']
        length = len(token_rows[index])
        lengths = observed_ids.offsets().diff().tolist()
        if lengths != [length] or str(observed_ids.offsets().device) != 'cpu':
            raise RuntimeError('original iterator/worker diff token lengths differ')
        if mini['position_ids'] is not before_pos or snap(observed_ids.values()) != before['ids_values']:
            raise RuntimeError('minibatch normalization changed the original CPU values/positions')
        record = dict(sample=index, before_CPU_metadata=before,
            after_CPU_offsets=snap(observed_ids.offsets()), original_worker_diff_lengths=lengths,
            exact_token_values=exact(observed_ids.values(), token_rows[index]),
            exact_four_channel_values=exact(observed_pos.values(), position_rows[index]),
            original_position_object_preserved=True, original_token_buffer_preserved=True)
        record['source_before_mini_to'] = dict(ids=snap(data['input_ids'].values()),
            positions=layout_predicates(data['position_ids']))
        report['latest_CPU_minibatch_validated'] = record
        save()
        moved = mini.to(cuda)
        record['source_after_mini_to'] = dict(ids=snap(data['input_ids'].values()),
            positions=layout_predicates(data['position_ids']))
        report['latest_CPU_minibatch_validated'] = record
        save()
        tu.maybe_fix_3d_position_ids(moved)
        record['actual_CUDA_fields'] = {}
        for name in ('input_ids', 'position_ids'):
            field = moved[name]
            if str(field.values().device) != str(cuda) or str(field.offsets().device) != str(cuda):
                raise RuntimeError('original public TensorDict transfer left inconsistent field placement')
            record['actual_CUDA_fields'][name] = dict(values=snap(field.values()), offsets=snap(field.offsets()))
        record['exact_CUDA_tokens'] = exact(moved['input_ids'].values(), token_rows[index])
        record['exact_CUDA_four_channels'] = exact(moved['position_ids'].values(), position_rows[index])
        report['records'].append(record); count += 1; save()
    if count != 2: raise RuntimeError('original iterator lost samples')
    for name, value in (('ids_values', ids.values()), ('ids_offsets', ids.offsets()),
                        ('positions_values', positions.values()), ('positions_offsets', positions.offsets())):
        if snap(value) != sources[name]: raise RuntimeError('iterator or metadata repair changed an original source')
    invalid_ids = torch.nested.nested_tensor_from_jagged(
        torch.tensor(token_rows[0]+token_rows[1], dtype=torch.int64, device=cuda),
        torch.tensor([0, 3, 7], dtype=torch.int64, device='cpu'), jagged_dim=1)
    invalid = tu.get_tensordict(tensor_dict={'input_ids': invalid_ids, 'position_ids': positions})
    try:
        tu.maybe_fix_3d_position_ids(invalid)
    except ValueError:
        if invalid['input_ids'] is not invalid_ids or invalid['position_ids'] is not positions: raise
    else:
        raise RuntimeError('CUDA values with inconsistent metadata were silently normalized')
    after_fallback = int(jt.core.backend_fallback_count())
    if before_fallback != 0 or after_fallback != 0: raise RuntimeError('backend fallback occurred')
    report.update(passed=True, finished=time.time(), actual_iterator_batches=count,
        original_source_buffers_unchanged=True, CUDA_mismatch_rejected_without_commit=True,
        fallback_before=before_fallback, fallback_after=after_fallback)
    save()
    print('JITTOR_VERL_CANONICAL_CPU_OFFSETS_PASSED '+json.dumps({'pid':os.getpid(),'report':str(out)}), flush=True)
    return report
