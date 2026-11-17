"""Affected private trainer padding in the same normal driver before main."""
import hashlib
import json
import os
from pathlib import Path
import time


def run_probe(path):
    import numpy as np
    import torch
    import jittor as jt
    import verl.trainer.ppo.v1.trainer_base as trainer
    from verl import DataProto
    from verl.utils import tensordict_utils as tu
    from jittor_verl import jagged_engine_fields as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    output = Path(path)
    if output.exists():
        raise ValueError('trainer padding check requires a fresh report')
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(pid=os.getpid(), started=time.time(), passed=False, records=[], source_contracts={},
        scope='three pinned private trainer padding RHS contracts; actual TensorDict/DataProto scalar fields and CUDA VJP, not entire trainer methods or model updates',
        same_normal_driver_original_main_follows=True, training_update_credit=0)
    def save():
        temporary = output.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2) + chr(10)); temporary.replace(output)
    save()
    raw = Path(trainer.__file__).read_bytes()
    if hashlib.sha256(raw).hexdigest() != bridge.PINS[bridge.TRAINER]:
        raise RuntimeError('original trainer module source differs')
    for name in ('_compute_old_log_prob', '_compute_advantage', '_compute_metrics'):
        method = getattr(trainer.PPOTrainer, name)
        original = getattr(method, '__wrapped__', None)
        if original is None or method.__globals__ is not vars(trainer):
            raise RuntimeError('normal private trainer padding hook is absent')
        expected = bridge._prepare(original, raw, trainer.__file__, 'PPOTrainer', name)
        closure = dict(zip(method.__code__.co_freevars,
                           (cell.cell_contents for cell in method.__closure__ or ())))
        if (bridge._code_contract(method.__code__) != bridge._code_contract(expected.__code__)
                or closure.get('_jittor_pad_data') is not bridge._padded_tensordict):
            raise RuntimeError('private trainer hook code/helper identity differs')
        report['source_contracts'][name] = dict(module_SHA256=bridge.PINS[bridge.TRAINER],
            normal_hook=True, original_globals=True, no_manual_patch=True, whole_method_executed=False)
    if jt.introspection.policy.runtime.backend_fallback != 'error':
        raise RuntimeError('trainer padding check requires error fallback policy')
    before_fallback = int(jt.core.backend_fallback_count())
    cuda = torch.device('cuda', torch.cuda.current_device())
    def array(value): return value.detach().cpu().numpy().copy()
    def snapshot(value):
        data = array(value)
        return dict(shape=list(value.shape), dtype=str(value.dtype), device=str(value.device),
                    SHA256=hashlib.sha256(data.tobytes(order='C')).hexdigest(), CUDA=tensor_cuda_evidence(value))
    def equal(value, expected):
        actual = array(value); target = np.asarray(expected, dtype=actual.dtype)
        if actual.shape != target.shape or not np.array_equal(actual, target):
            raise RuntimeError('trainer padding exact values/shape differ')
        return dict(exact_equal=True, shape=list(actual.shape), dtype=str(actual.dtype),
                    actual_SHA256=hashlib.sha256(actual.tobytes(order='C')).hexdigest(),
                    expected_SHA256=hashlib.sha256(target.tobytes(order='C')).hexdigest())
    offsets = jt.array([0, 2, 5], dtype='int64')
    offset_before = snapshot(offsets)
    fields = {}
    expected = {}
    sources = {}
    for name, dtype, values in (
        ('old_log_probs', torch.float16, [1, 2, 3, 4, 5]),
        ('entropy', torch.float32, [2, 4, 6, 8, 10]),
        ('response_mask', torch.int64, [1, 1, 1, 1, 1]),
        ('valid_bits', torch.bool, [True, False, True, True, False])):
        dense = torch.tensor(values, dtype=dtype, device=cuda)
        sources[name] = snapshot(dense)
        fields[name] = torch.nested.nested_tensor_from_jagged(dense, offsets)
        expected[name] = [values[:2] + [0], values[2:]]
    dense_keep = torch.tensor([[7], [8]], dtype=torch.int64, device=cuda)
    fields['dense_keep'] = dense_keep
    marker = 'private-trainer-padding-transport'
    data = tu.get_tensordict(tensor_dict=fields, non_tensor_dict={'padding_marker': marker})
    if tuple(data.batch_size) != (2,):
        raise RuntimeError('real TensorDict wrapper did not preserve sample batch')
    observed = dict(status='not executed')
    try:
        data.to_padded_tensor()
    except AttributeError as error:
        if "has no attribute 'to_padded_tensor'" not in str(error): raise
        observed = dict(status='actual original missing nested padding reproduced',
                        error_type=type(error).__name__, error=str(error))
    else:
        observed = dict(status='original naturally succeeded; private after checked separately')
    padded = bridge._padded_tensordict(data, torch)
    proto = DataProto(batch=padded)
    if proto.batch is not padded or tuple(proto.batch.batch_size) != (2,):
        raise RuntimeError('actual DataProto changed padded TensorDict/sample batch')
    if padded['dense_keep'] is not dense_keep:
        raise RuntimeError('dense trainer field identity changed')
    if tu.get_non_tensor_data(padded, 'padding_marker', None) != marker:
        raise RuntimeError('trainer padding lost actual non-tensor metadata')
    for name in expected:
        value = proto.batch[name]
        if value.dtype != fields[name].dtype or value.device != fields[name].device:
            raise RuntimeError('trainer padding changed field dtype/device')
        if sources[name] != snapshot(fields[name].values()):
            raise RuntimeError('trainer padding changed original source buffer')
        report['records'].append(dict(field=name, actual_padded=snapshot(value),
            exact_values=equal(value, expected[name]), original_source_unchanged=True))
        save()
    # The original next consumer of the old-log-prob trainer's padded fields.
    aggregate = trainer.agg_loss(loss_mat=proto.batch['entropy'],
        loss_mask=proto.batch['response_mask'], loss_agg_mode='token-mean', loss_scale_factor=None)
    if array(aggregate).size != 1 or float(aggregate.item()) != 6.0:
        raise RuntimeError('original entropy aggregation differs from expected token mean')
    report['original_entropy_aggregation'] = dict(actual=snapshot(aggregate), exact_scalar_value=6.0)
    with torch.enable_grad():
        leaf = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float32, device=cuda).requires_grad_(True)
        grad_source = snapshot(leaf)
        grad_td = tu.get_tensordict(tensor_dict={'advantages':
            torch.nested.nested_tensor_from_jagged(leaf, offsets)})
        result = bridge._padded_tensordict(grad_td, torch)['advantages']
        gradient, = torch.autograd.grad(torch.sum(result, dtype=torch.float32), leaf)
        report['ordinary_VJP'] = dict(actual_output=snapshot(result),
            exact_output=equal(result, [[1, 2, 0], [3, 4, 5]]), actual_gradient=snapshot(gradient),
            exact_gradient=equal(gradient, [1, 1, 1, 1, 1]),
            actual_constant_padding_zero=True, original_source_unchanged=grad_source == snapshot(leaf))
        if not report['ordinary_VJP']['original_source_unchanged']:
            raise RuntimeError('trainer padding VJP changed its source')
    if offset_before != snapshot(offsets):
        raise RuntimeError('trainer padding changed original offsets bytes/device/pointer')
    after_fallback = int(jt.core.backend_fallback_count())
    if before_fallback != 0 or after_fallback != 0:
        raise RuntimeError('backend fallback occurred in trainer padding check')
    report.update(passed=True, finished=time.time(), observed_original=observed,
        actual_TensorDict_class=type(data).__module__+'.'+type(data).__name__,
        actual_DataProto_class=type(proto).__module__+'.'+type(proto).__name__,
        dense_identity_preserved=True, non_tensor_marker_preserved=True,
        original_offsets=offset_before, original_offsets_unchanged=True,
        fallback_before=before_fallback, fallback_after=after_fallback)
    save()
    print('JITTOR_VERL_TRAINER_PADDING_PASSED ' + json.dumps({'pid':os.getpid(), 'report':str(output)}), flush=True)
    return report
