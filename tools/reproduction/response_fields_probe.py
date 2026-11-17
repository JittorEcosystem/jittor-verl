"""Affected-only real CUDA response-field consumer check before original GRPO.

Runs in the same normally bootstrapped driver PID. No weights, model, reward,
training batch or optimizer is created. The original full main follows only on
success; historical component probes are not replayed or assigned new credit.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import time


def run_probe(path):
    import numpy as np
    import torch
    import jittor as jt
    import verl.workers.utils.padding as padding
    import verl.trainer.ppo.v1.trainer_base as trainer
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    from jittor_verl.jagged_engine_fields import PINS, PADDING, TRAINER, _code_contract, _prepare
    output = Path(path)
    if output.exists():
        raise ValueError('affected response probe output must be a fresh path')
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'scope': 'affected CUDA response_from/to consumers and native offset expressions only; no original metrics result/model/training update credit',
              'pid': os.getpid(), 'started': time.time(), 'passed': False,
              'same_driver_process_original_main_follows': True, 'records': [], 'source_contracts': {}}
    def save():
        temporary = output.with_suffix(output.suffix + '.tmp')
        temporary.write_text(json.dumps(report, indent=2) + chr(10)); temporary.replace(output)
    save()
    source = Path(padding.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != PINS[PADDING]:
        raise RuntimeError('actual original padding source differs from qualified consumer')
    if hashlib.sha256(Path(trainer.__file__).read_bytes()).hexdigest() != PINS[TRAINER]:
        raise RuntimeError('actual original trainer source differs from qualified metrics expressions')
    for name, expected in [('response_from_nested', '41a4bf54aa981c0993b7ba7a424c5d38378f8d434e18bc04c7ad7a59f6846986'),
                           ('response_to_nested', 'a2272158cd69af64f48e25b6aaab43bafd5135f43213e477ffc69110d5bdc437')]:
        function = getattr(padding, name); original = getattr(function, '__wrapped__', None)
        if original is None or function.__globals__ is not vars(padding) or getattr(trainer, name) is not function:
            raise RuntimeError('normal response adapter registration/real trainer alias is missing')
        if hashlib.sha256(inspect.getsource(original).encode()).hexdigest() != expected:
            raise RuntimeError('original response function source changed')
        expected_function = _prepare(original, source, str(Path(padding.__file__)), None, name)
        if _code_contract(function.__code__) != _code_contract(expected_function.__code__):
            raise RuntimeError('actual owned response consumer code differs from its exact AST clone')
        report['source_contracts'][name] = {'original_source_SHA': expected, 'module_SHA': PINS[PADDING],
            'normal_hook_installed': True, 'actual_trainer_bound_alias_identical': True,
            'actual_original_globals': True, 'no_probe_manual_patch': True}
    method = trainer.PPOTrainer._compute_metrics
    if getattr(method, '__wrapped__', None) is None or method.__globals__ is not vars(trainer):
        raise RuntimeError('normal metrics offset consumer hook is missing')
    metrics_expected = _prepare(method.__wrapped__, Path(trainer.__file__).read_bytes(), str(Path(trainer.__file__)), 'PPOTrainer', '_compute_metrics')
    if _code_contract(method.__code__) != _code_contract(metrics_expected.__code__):
        raise RuntimeError('actual metrics offset hook differs from exact two-expression AST clone')
    report['source_contracts']['metrics'] = {'original_module_SHA': PINS[TRAINER],
        'normal_hook_installed': True, 'scope': 'source/runtime exact two RHS expressions plus actual native carrier below, not whole metrics computation'}
    if jt.introspection.policy.runtime.backend_fallback != 'error':
        raise RuntimeError('affected CUDA consumer requires actual fallback error policy')
    before_fallback = int(jt.core.backend_fallback_count())
    device = torch.device('cuda', torch.cuda.current_device())
    def array(value): return value.detach().cpu().numpy().copy()
    def snapshot(value):
        data = array(value)
        return {'dtype': str(value.dtype), 'shape': list(value.shape), 'declared_device': str(value.device),
                'sha256': hashlib.sha256(data.tobytes(order='C')).hexdigest(), 'CUDA': tensor_cuda_evidence(value)}
    def equal(actual, expected, label):
        value = array(actual); expected = np.asarray(expected, dtype=value.dtype)
        if value.shape != expected.shape or not np.array_equal(value, expected):
            raise RuntimeError('affected consumer exact ' + label + ' mismatch')
        return {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': hashlib.sha256(value.tobytes(order='C')).hexdigest(),
                'expected_sha256': hashlib.sha256(expected.tobytes(order='C')).hexdigest(), 'exact_equal': True}
    def native_offsets(values):
        # Public Native factory, the exact carrier class seen in the real failure.
        result = jt.array(values, dtype='int64')
        if not isinstance(result, jt.Var): raise RuntimeError('offset carrier is not actual NativeVar')
        evidence = tensor_cuda_evidence(result)
        if evidence['pointer_memory_type'] != 2: raise RuntimeError('native offset was not actually CUDA')
        return result
    sequence_offsets = native_offsets([0, 6, 13]); mask_offsets = native_offsets([0, 2, 5])
    mask_values = torch.tensor([1, 1, 1, 1, 1], dtype=torch.int64, device=device)
    mask = torch.nested.nested_tensor_from_jagged(mask_values, mask_offsets)
    offset_before = [snapshot(value) for value in (sequence_offsets, mask_offsets)]
    with torch.enable_grad():
        for name, dtype in [('response_from_nested', torch.float16), ('response_to_nested', torch.float32)]:
            if name == 'response_from_nested':
                leaf = torch.tensor(list(range(13)), dtype=dtype, device=device).requires_grad_(True)
                argument = torch.nested.nested_tensor_from_jagged(leaf, sequence_offsets)
                expected = [3, 4, 9, 10, 11]; expected_gradient = [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0]
            else:
                leaf = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=dtype, device=device).requires_grad_(True)
                argument = leaf; expected = [0, 1, 3, 4, 5]; expected_gradient = [[1, 1, 0], [1, 1, 1]]
            source_before = snapshot(leaf)
            function = getattr(padding, name)
            observed_before = {'status': 'not executed'}
            try:
                before_result = function.__wrapped__(argument, mask)
            except AttributeError as error:
                if "has no attribute 'diff'" not in str(error): raise
                observed_before = {'status': 'actual missing NativeVar.diff observed', 'error_type': type(error).__name__, 'error': str(error)}
            else:
                observed_before = {'status': 'original naturally succeeded', 'values': snapshot(before_result.values())}
            result = function(argument, mask)
            if result.dtype != leaf.dtype or result.device != leaf.device:
                raise RuntimeError('affected response consumer changed dtype/device')
            value_check = equal(result.values(), expected, 'left-shift/from or to valid rows')
            offset_check = equal(result.offsets(), [0, 2, 5], 'output offsets')
            loss = torch.sum(result.values(), dtype=torch.float32)
            gradient, = torch.autograd.grad(loss, leaf)
            grad_check = equal(gradient, expected_gradient, 'ordinary gradient including zero padding')
            gradient_array = array(gradient)
            if not np.isfinite(gradient_array).all() or not np.any(gradient_array != 0):
                raise RuntimeError('affected consumer gradient must be finite and nonzero')
            source_after = snapshot(leaf)
            if source_before != source_after:
                raise RuntimeError('affected consumer changed original source bytes/residency')
            report['records'].append({'consumer': name, 'observed_original': observed_before,
                'actual_input': source_before, 'result_values': snapshot(result.values()), 'value_check': value_check,
                'offset_check': offset_check, 'gradient_check': grad_check, 'actual_gradient': snapshot(gradient),
                'finite_nonzero_gradient': True, 'padding_gradient_zero': True, 'source_unchanged': True,
                'mask_lengths': [2, 3], 'sequence_lengths': [6, 7], 'original_left_shift_preserved': True})
            save()
    metrics = []
    for field, values, expected in [('prompts', [0, 4, 8], [4, 4]), ('responses', [0, 2, 5], [2, 3])]:
        offsets = native_offsets(values)
        field_tensor = torch.nested.nested_tensor_from_jagged(
            torch.tensor(list(range(values[-1])), dtype=torch.int64, device=device), offsets)
        if field_tensor.offsets() is not offsets:
            raise RuntimeError('canonical metrics field did not preserve its actual native offsets')
        original_status = 'original naturally succeeded'
        try:
            field_tensor.offsets().diff()
        except AttributeError as error:
            if "has no attribute 'diff'" not in str(error): raise
            original_status = 'actual missing NativeVar.diff observed'
        lengths = torch.diff(field_tensor.offsets())
        metrics.append({'field': field, 'actual_carrier': type(offsets).__module__ + '.' + type(offsets).__name__,
            'original_expression': original_status, 'exact_public_diff': equal(lengths, expected, field+' lengths'),
            'actual_offset': snapshot(offsets), 'actual_lengths': snapshot(lengths),
            'scope': 'same actual native field-carrier expression only, original metrics method not executed'})
    if offset_before != [snapshot(value) for value in (sequence_offsets, mask_offsets)]:
        raise RuntimeError('consumer changed original native offset buffers/device')
    after_fallback = int(jt.core.backend_fallback_count())
    if before_fallback != 0 or after_fallback != 0: raise RuntimeError('actual fallback observed in affected CUDA consumer')
    report.update(metrics_native_offset_expressions=metrics, fallback_before=before_fallback,
                  fallback_after=after_fallback, passed=True, finished=time.time(),
                  original_mask_and_offset_buffers_unchanged=True)
    save()
    print('JITTOR_VERL_AFFECTED_RESPONSE_CONSUMERS_PASSED ' + json.dumps({'pid': os.getpid(), 'output': str(output), 'records': len(report['records']), 'fallback_after': after_fallback}), flush=True)
    return report


def run_ppo_loss_probe(path):
    """Original loss entry and four differentiable input VJPs, no model/optimizer."""
    import ast
    import functools
    import numpy as np
    import torch
    import jittor as jt
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils import padding, losses
    from verl.workers import engine_workers
    from verl.trainer.ppo import core_algos
    from verl.workers.config.actor import FSDPActorConfig
    from verl.workers.config.engine import FSDPEngineConfig
    from jittor_verl import jagged_engine_fields as adapter
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    out=Path(path)
    if out.exists(): raise ValueError('original PPO loss check requires a fresh output')
    out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(pid=os.getpid(),started=time.time(),passed=False,records=[],
        scope='original private PPO loss, original worker module alias and exact original partial-binding expression; complete tiny loss/VJP only, no actual Worker/model/optimizer/training credit',
        same_normal_driver_original_main_follows=True,training_update_credit=0)
    def save():
        q=out.with_suffix('.json.tmp');q.write_text(json.dumps(report,indent=2)+chr(10));q.replace(out)
    save()
    for module,pin in ((padding,adapter.PINS[adapter.PADDING]),(losses,adapter.PINS[adapter.LOSSES]),
                       (core_algos,'a54b6d812db4441e8b0989ae69d2c46b0a0a7b584296f73d8316f264462c37cb'),
                       (engine_workers,'ff9a0ebd003e52a4c6d9c14d853df8d624dd6f5f514b456ca0ccc09510e31265')):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=pin:
            raise RuntimeError('actual original PPO loss dependency source changed')
    for module,name in ((padding,'no_padding_2_padding'),(losses,'ppo_loss')):
        fn=getattr(module,name);original=getattr(fn,'__wrapped__',None)
        if original is None or fn.__globals__ is not vars(module):
            raise RuntimeError('normal original loss consumer hook/global identity missing')
        expected=adapter._prepare(original,Path(module.__file__).read_bytes(),str(Path(module.__file__)),None,name)
        if adapter._code_contract(fn.__code__)!=adapter._code_contract(expected.__code__):
            raise RuntimeError('actual loss consumer code differs from its pinned private clone')
    if losses.no_padding_2_padding is not padding.no_padding_2_padding or engine_workers.ppo_loss is not losses.ppo_loss:
        raise RuntimeError('actual loss or Worker imported bound alias is stale')
    captures=dict(zip(losses.ppo_loss.__code__.co_freevars,(c.cell_contents for c in losses.ppo_loss.__closure__ or ())))
    if captures.get('_jittor_pad_data') is not adapter._padded_tensordict:
        raise RuntimeError('normal loss padding helper closure identity changed')
    worker_tree=ast.parse(Path(engine_workers.__file__).read_text())
    expression=ast.dump(ast.parse('self.loss_fn = partial(ppo_loss, config=actor_config)').body[0])
    if sum(ast.dump(node)==expression for node in ast.walk(worker_tree))!=1:
        raise RuntimeError('original Worker partial loss binding expression changed')
    if core_algos.get_policy_loss_fn('vanilla') is not core_algos.compute_policy_loss_vanilla:
        raise RuntimeError('actual original vanilla policy registry entry changed')
    report['source_contracts']=dict(padding_SHA=adapter.PINS[adapter.PADDING],losses_SHA=adapter.PINS[adapter.LOSSES],
        core_algos_SHA='a54b6d812db4441e8b0989ae69d2c46b0a0a7b584296f73d8316f264462c37cb',
        worker_SHA='ff9a0ebd003e52a4c6d9c14d853df8d624dd6f5f514b456ca0ccc09510e31265',
        normal_hook=True,original_globals=True,no_manual_patch=True,actual_loss_padding_alias=True,
        actual_worker_ppo_alias=True,original_worker_partial_expression=True,actual_original_vanilla_registry=True,
        actual_worker_instance_constructed=False)
    if jt.introspection.policy.runtime.backend_fallback!='error':
        raise RuntimeError('original PPO loss check requires actual fallback error policy')
    before_fallback=int(jt.core.backend_fallback_count());device=torch.device('cuda',torch.cuda.current_device())
    def array(value): return value.detach().cpu().numpy().copy()
    def snap(value):
        a=array(value)
        return dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device),
                    SHA256=hashlib.sha256(a.tobytes(order='C')).hexdigest(),CUDA=tensor_cuda_evidence(value))
    def packed(value,offsets): return torch.nested.nested_tensor_from_jagged(value,offsets)
    prompt_offsets=jt.array([0,4,8],dtype='int64');response_offsets=jt.array([0,2,5],dtype='int64')
    sequence_offsets=jt.array([0,6,13],dtype='int64')
    prompts=packed(torch.tensor(list(range(8)),dtype=torch.int64,device=device),prompt_offsets)
    responses=packed(torch.tensor(list(range(5)),dtype=torch.int64,device=device),response_offsets)
    if callable(getattr(prompt_offsets,'diff',None)):
        report['original_native_offset_method']='naturally available'
    else: report['original_native_offset_method']='NativeVar.diff unavailable'
    offset_before=[snap(v)for v in (prompt_offsets,response_offsets,sequence_offsets)]
    indices=np.asarray([3,4,9,10,11],dtype=np.int64)
    for dtype,entropy_coeff in ((torch.float16,0.0),(torch.float32,0.125)):
        # F16 follows the current full entropy coefficient; F32 exercises the
        # optional original entropy branch with an explicit tiny-only setting.
        with torch.enable_grad():
            leaf=torch.tensor([-.8+.025*i for i in range(13)],dtype=dtype,device=device).requires_grad_(True)
            entropy_leaf=torch.tensor([.9+.03*i for i in range(13)],dtype=torch.float32,device=device).requires_grad_(True)
            selected=array(leaf)[indices].astype(np.float64)
            deltas=np.asarray([.3,-.3,-.1,.2,.05],dtype=np.float64)
            old_leaf=torch.tensor((selected-deltas).astype(np.float32),dtype=torch.float32,device=device).requires_grad_(True)
            advantage_leaf=torch.tensor([1,-.5,.75,-1,.25],dtype=torch.float32,device=device).requires_grad_(True)
            mask=packed(torch.ones(5,dtype=torch.int64,device=device),response_offsets)
            data=tu.get_tensordict(tensor_dict=dict(prompts=prompts,responses=responses,response_mask=mask,
                old_log_probs=packed(old_leaf,response_offsets),advantages=packed(advantage_leaf,response_offsets)))
            tu.assign_non_tensor(data,dp_size=2,batch_num_tokens=10,global_batch_size=4,max_response_len=3)
            model_output=dict(log_probs=packed(leaf,sequence_offsets),entropy=packed(entropy_leaf,sequence_offsets))
            def config():
                return FSDPActorConfig(rollout_n=4,ppo_mini_batch_size=2,ppo_micro_batch_size_per_gpu=1,
                    use_torch_compile=False,loss_agg_mode='token-mean',entropy_coeff=entropy_coeff,
                    use_kl_loss=False,fsdp_config=FSDPEngineConfig(model_dtype='fp16'))
            # Observe originals without repairing them in this probe. Original
            # ppo_loss globals already point at the normally installed offset
            # helper, exposing its separate original TensorDict padding call.
            original_offset_status={}
            try:
                before=padding.no_padding_2_padding.__wrapped__(model_output['log_probs'],data)
            except AttributeError as error:
                if "has no attribute 'diff'" not in str(error): raise
                original_offset_status=dict(status='actual original NativeVar.diff error',error=str(error))
            else: original_offset_status=dict(status='original naturally returned',output=snap(before))
            original_loss_status={}
            try:
                before_loss,_=losses.ppo_loss.__wrapped__(config(),model_output,data)
            except AttributeError as error:
                if 'to_padded_tensor' not in str(error): raise
                original_loss_status=dict(status='actual original TensorDict padding error',error=str(error))
            else: original_loss_status=dict(status='original naturally returned',loss=snap(before_loss))
            inputs=(leaf,entropy_leaf,old_leaf,advantage_leaf);source_before=[snap(v)for v in inputs]
            cfg=config();actual_partial=functools.partial(engine_workers.ppo_loss,config=cfg)
            if actual_partial.func is not losses.ppo_loss or actual_partial.keywords['config']is not cfg:
                raise RuntimeError('actual original Worker-form partial binding differs')
            observed,metrics=actual_partial(model_output=model_output,data=data)
            gradients=torch.autograd.grad(observed,inputs)
            observed_array=array(observed)
            old=array(old_leaf).astype(np.float64);adv=array(advantage_leaf).astype(np.float64)
            ratio=np.exp(selected-old);clipped=np.clip(ratio,.8,1.2)
            raw=-adv*ratio;clip=-adv*clipped;primary=np.maximum(raw,clip)
            final=np.where(adv<0,np.minimum(-adv*3,primary),primary)
            active=(raw>clip)&((adv>=0)|(primary<(-adv*3)))
            # At strict interior equality raw==clip, both paths are the same
            # un-clipped function. None of these values are clipping boundaries.
            active|=(ratio>.8)&(ratio<1.2)&((adv>=0)|(primary<(-adv*3)))
            scale=2.0/10.0
            expected_log=np.zeros(13,dtype=np.float64);expected_log[indices]=np.where(active,-adv*ratio*scale,0)
            expected_old=-expected_log[indices]
            effective=np.where(adv<0,np.minimum(3,np.maximum(ratio,clipped)),np.minimum(ratio,clipped))
            expected_adv=-effective*scale
            expected_entropy=np.zeros(13,dtype=np.float64);expected_entropy[indices]=-entropy_coeff*scale
            expected_loss=float(final.sum()*scale-entropy_coeff*array(entropy_leaf)[indices].astype(np.float64).sum()*scale)
            atol,rtol=(5e-3,5e-3)if dtype==torch.float16 else(3e-5,3e-5)
            if observed_array.size!=1 or not np.isfinite(observed_array).all() or not np.allclose(float(observed_array.reshape(-1)[0]),expected_loss,atol=atol,rtol=rtol):
                raise RuntimeError('original PPO loss differs from independent clipped-ratio/entropy formula')
            grad_records=[]
            for name,gradient,expected in zip(('log_probs','entropy','old_log_probs','advantages'),gradients,
                    (expected_log,expected_entropy,expected_old,expected_adv)):
                a=array(gradient)
                if a.shape!=expected.shape or not np.isfinite(a).all() or not np.allclose(a,expected,atol=atol,rtol=rtol):
                    raise RuntimeError('original PPO loss full input VJP differs: '+name)
                if not np.array_equal(a[expected==0],np.zeros_like(a[expected==0])):
                    raise RuntimeError('original PPO loss propagated gradient through ignored/clipped/padded positions')
                grad_records.append(dict(input=name,actual=snap(gradient),expected=expected.tolist(),
                    max_abs_error=float(np.max(np.abs(a.astype(np.float64)-expected))),zero_positions_exact=True))
            if not np.any(array(gradients[0])!=0):raise RuntimeError('PPO loss gradient is zero')
            source_after=[snap(v)for v in inputs]
            if source_after!=source_before:raise RuntimeError('PPO loss altered original input buffers/device/dtype')
            if [snap(v)for v in (prompt_offsets,response_offsets,sequence_offsets)]!=offset_before:
                raise RuntimeError('PPO loss altered original metadata buffers/device/dtype')
            report['records'].append(dict(dtype=str(dtype),entropy_coeff=entropy_coeff,
                config_class=type(cfg).__module__+'.'+type(cfg).__name__,config_global_batch_info=cfg.global_batch_info,
                original_offset_observation=original_offset_status,original_loss_observation=original_loss_status,
                loss=snap(observed),independent_loss=expected_loss,all_input_VJPs=grad_records,
                sources=source_before,original_source_buffers_unchanged=True,
                metrics_keys=sorted(metrics),atol=atol,rtol=rtol));save()
    after_fallback=int(jt.core.backend_fallback_count())
    if before_fallback!=0 or after_fallback!=0:raise RuntimeError('PPO loss backend fallback occurred')
    report.update(passed=True,finished=time.time(),fallback_before=before_fallback,fallback_after=after_fallback)
    save();return report
