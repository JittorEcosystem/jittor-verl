"""Pinned original LM-head field preparation on tiny real CUDA tensors.

No weights, model inference, replacement engine, or whole-GRPO update credit.
"""
from pathlib import Path
import hashlib
import inspect
import json
import os
import traceback


def run_probe(output, target_device, rank, expected_uuid):
    import numpy as np
    import torch
    import jittor as jt
    from tensordict import TensorDict
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl as original_engine
    from jittor_verl import jagged_engine_fields as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    from jittor_verl.jagged_positions import _position_storage_pointer
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    proof = dict(passed=False, rank=rank, source_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope='original inputs/outputs layout and logits VJP only; no weights/inference/GRPO update credit', records=[], stages=[])
    def save():
        path.write_text(json.dumps(proof, indent=2) + '\n')
    def array(value):
        return np.asarray(value.detach().cpu().tolist())
    def digest(value):
        a = np.ascontiguousarray(value)
        return dict(shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(a.tobytes()).hexdigest())
    def physical(value):
        evidence = tensor_cuda_evidence(value)
        if (evidence['GPU_UUID'] != expected_uuid or evidence['pointer_memory_type'] != 2
                or not evidence['is_jittor_tensor']):
            raise AssertionError('prepared field is not on this actor actual allocated CUDA')
        return evidence
    try:
        if not torch.distributed.is_initialized() or not bridge.enabled():
            raise RuntimeError('original engine layout probe requires real initialized PG and enabled own bridge')
        before = int(jt.core.backend_fallback_count())
        if before or str(jt.introspection.policy.runtime.backend_fallback) != 'error':
            raise RuntimeError('layout probe requires actual fallback0/error policy')
        from jittor_verl import logprob_row_shapes
        from verl.utils import torch_functional
        row_function = torch_functional.logprobs_from_logits_v2
        if (not logprob_row_shapes.enabled() or getattr(row_function, '__wrapped__', None) is None
                or row_function.__globals__ is not vars(torch_functional)
                or tuple(cell.cell_contents for cell in (row_function.__closure__ or ())) != (logprob_row_shapes._normalize_row_reduction,)):
            raise RuntimeError('normal private row-shape hook not installed before actual engine probe')
        proof['row_normalizer_hook'] = dict(installed_by_normal_entry=True, original_function_source_SHA=hashlib.sha256(inspect.getsource(row_function.__wrapped__).encode()).hexdigest(), original_module_SHA=hashlib.sha256(Path(torch_functional.__file__).read_bytes()).hexdigest(), probe_did_not_patch=True)
        hook_records = []
        for name in ('prepare_model_inputs', 'prepare_model_outputs', 'forward_step'):
            replacement = getattr(original_engine.FSDPEngineWithLMHead, name)
            wrapped = getattr(replacement, '__wrapped__', None)
            cells = {} if replacement.__closure__ is None else dict(zip(replacement.__code__.co_freevars, (c.cell_contents for c in replacement.__closure__)))
            if (wrapped is None or replacement.__globals__ is not vars(original_engine)
                    or (name == 'prepare_model_inputs' and cells.get('_jittor_pad_field') is not bridge._padded_field)
                    or (name == 'prepare_model_outputs' and cells.get('_jittor_pack_rows') is not bridge._packed_rows)):
                raise RuntimeError('normal original engine consumer bridge not installed before probe: ' + name)
            hook_records.append(dict(method=name, owner=original_engine.FSDPEngineWithLMHead.__module__,
                                     wrapped_source_SHA=hashlib.sha256(inspect.getsource(wrapped).encode()).hexdigest(),
                                     original_globals=True, actual_closure_helpers=True))
        if hashlib.sha256(Path(original_engine.__file__).read_bytes()).hexdigest() != bridge.PINS[bridge.ENGINE]:
            raise RuntimeError('original full engine module changed')
        # Use the real original engine constructor/configs and real device mesh.
        # initialize() is deliberately not called: it would load model weights.
        model_path = os.environ['JITTOR_VERL_ENGINE_FIELDS_MODEL']
        model_config = original_engine.HFModelConfig(path=model_path, use_remove_padding=False,
                         override_config={'attn_implementation': 'eager'}, load_tokenizer=False)
        engine_config = original_engine.FSDPEngineConfig(strategy='fsdp2', fsdp_size=-1,
                         ulysses_sequence_parallel_size=1, use_torch_compile=False, pad_to_length=False,
                         entropy_checkpointing=False, model_dtype='fp16')
        engine = original_engine.FSDPEngineWithLMHead(model_config, engine_config,
                         original_engine.FSDPOptimizerConfig(), original_engine.CheckpointConfig())
        if type(engine) is not original_engine.FSDPEngineWithLMHead or hasattr(engine, 'module'):
            raise AssertionError('expected actual original uninitialized engine, without model weights')
        proof['original_engine'] = dict(class_name=type(engine).__qualname__, module=type(engine).__module__,
                          original_module_SHA=bridge.PINS[bridge.ENGINE], initialized=False,
                          weights_loaded=False, model_architectures=list(model_config.architectures),
                          use_remove_padding=False, use_fused_kernels=False, sequence_parallel_size=1,
                          original_constructor=True, hooks=hook_records)
        lengths = (244, 577)
        vocab = 8
        ids_python = [[(sample * 3 + token * 5 + 1) % vocab for token in range(length)]
                      for sample, length in enumerate(lengths)]
        positions_python = [[[sample * 1000000 + channel * 100000 + token for token in range(length)]
                             for channel in range(4)] for sample, length in enumerate(lengths)]
        # Reproduce the exact original TensorDict positional-int transfer boundary.
        # This uses real TQ packing/TD/nested carriers and no model weights.
        cpu_rows = [torch.tensor(row, dtype=torch.int64, device='cpu') for row in ids_python]
        cpu_positions = [torch.tensor(row, dtype=torch.int64, device='cpu') for row in positions_python]
        transported = TensorDict(dict(input_ids=AsyncSimpleStorageManager._pack_field_values(cpu_rows),
                                      position_ids=AsyncSimpleStorageManager._pack_field_values(cpu_positions),
                                      loss_mask=AsyncSimpleStorageManager._pack_field_values([
                                          torch.tensor([1] * n, dtype=torch.int64, device='cpu') for n in lengths]),
                                      advantages=torch.tensor([1., -1.], dtype=torch.float32, device='cpu')),
                                 batch_size=[2])
        tu.maybe_fix_3d_position_ids(transported)
        source_copies = {name: array(transported[name].values()).copy()
                         for name in ('input_ids', 'position_ids', 'loss_mask')}
        target_index = original_engine.get_device_id()
        device_name = original_engine.get_device_name()
        if device_name != 'cuda' or type(target_index) is not int:
            raise AssertionError('this actual probe declares CUDA with the original integer device getter')
        bare = transported.to(target_index)
        bare_devices = {name: str(bare[name].values().device)
                        for name in ('input_ids', 'position_ids', 'loss_mask')}
        explicit_target = torch.device(device_name, target_index)
        moved = transported.to(explicit_target)
        moved_fields = {}
        for name in ('input_ids', 'position_ids', 'loss_mask'):
            field = moved[name]
            np.testing.assert_array_equal(array(field.values()), source_copies[name])
            np.testing.assert_array_equal(array(transported[name].values()), source_copies[name])
            moved_fields[name] = dict(values=physical(field.values()), offsets=physical(field.offsets()),
                                     source_values_device=str(transported[name].values().device),
                                     unchanged_values=digest(source_copies[name]))
        moved_fields['advantages'] = physical(moved['advantages'])
        for key, value in dict(use_remove_padding=False, use_fused_kernels=False, pad_token_id=0,
                               calculate_entropy=True, calculate_sum_pi_squared=True, temperature=1.).items():
            tu.assign_non_tensor_data(moved, key, value)
        cpu_prepared, cpu_output_args = engine.prepare_model_inputs(moved)
        expected_cpu_pos = np.zeros((4, 2, max(lengths)), dtype=np.int64)
        for sample, length in enumerate(lengths): expected_cpu_pos[:, sample, :length] = positions_python[sample]
        np.testing.assert_array_equal(array(cpu_prepared['position_ids']), expected_cpu_pos)
        prepared_evidence = {name: physical(cpu_prepared[name])
                             for name in ('input_ids', 'position_ids', 'attention_mask')}
        physical(cpu_output_args['input_ids_rmpad_rolled'])
        # Consume the actual positions using the fixed original HF RoPE class.
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5 import modeling_qwen3_5
        model_source = hashlib.sha256(Path(modeling_qwen3_5.__file__).read_bytes()).hexdigest()
        if model_source != 'd67880b98f47d55a9d40679c901a740aa0618b97458824cab2abe9a1f7861be6':
            raise AssertionError('actual original Qwen rotary source changed')
        config = Qwen3_5TextConfig(hidden_size=16, num_attention_heads=2, num_key_value_heads=2,
                   head_dim=8, max_position_embeddings=2097152,
                   rope_parameters=dict(rope_type='default', rope_theta=10000.,
                                        partial_rotary_factor=1., mrope_section=[1, 1, 2]))
        rope = modeling_qwen3_5.Qwen3_5TextRotaryEmbedding(config, device=explicit_target)
        hidden = torch.zeros((2, max(lengths), 16), dtype=torch.float32, device=explicit_target)
        original_position_copy = array(cpu_prepared['position_ids']).copy()
        cos, sin = rope(hidden, cpu_prepared['position_ids'][1:])
        inv = np.power(np.float32(10000.), -np.arange(0, 8, 2, dtype=np.float32) / np.float32(8.))
        freqs = expected_cpu_pos[1:].astype(np.float32)[:, :, :, None] * inv[None, None, None, :]
        mixed = freqs[0].copy(); mixed[..., 1:3:3] = freqs[1, ..., 1:3:3]
        mixed[..., 2:6:3] = freqs[2, ..., 2:6:3]
        emb = np.concatenate((mixed, mixed), axis=-1)
        np.testing.assert_allclose(array(cos), np.cos(emb), atol=5e-3, rtol=5e-3)
        np.testing.assert_allclose(array(sin), np.sin(emb), atol=5e-3, rtol=5e-3)
        np.testing.assert_array_equal(array(cpu_prepared['position_ids']), original_position_copy)
        proof['CPU_transport_explicit_device_RoPE'] = dict(passed=True,
            original_integer_target=target_index, original_device_kind=device_name,
            actual_bareint_values_devices=bare_devices, explicit_target=str(explicit_target),
            actual_forward_hook_installed=getattr(original_engine.FSDPEngineWithLMHead.forward_step, '__wrapped__', None) is not None,
            tensor_fields=moved_fields, prepared_fields=prepared_evidence,
            original_source_buffers_unchanged=True, all_four_channels=digest(original_position_copy),
            original_Qwen_module_SHA=model_source, real_RoPE_class=type(rope).__qualname__,
            original_RoPE_called=True, cos=physical(cos), sin=physical(sin),
            cosine_max_error=float(np.max(np.abs(array(cos)-np.cos(emb)))),
            sine_max_error=float(np.max(np.abs(array(sin)-np.sin(emb)))),
            fallback_count=int(jt.core.backend_fallback_count()))
        save()
        ids_rows = [torch.tensor(row, dtype=torch.int64, device=target_device) for row in ids_python]
        position_rows = [torch.tensor(row, dtype=torch.int64, device=target_device) for row in positions_python]
        data = TensorDict(dict(input_ids=AsyncSimpleStorageManager._pack_field_values(ids_rows),
                              position_ids=AsyncSimpleStorageManager._pack_field_values(position_rows)), batch_size=[2])
        tu.maybe_fix_3d_position_ids(data)
        ids, positions = data['input_ids'], data['position_ids']
        snapshots = [(value, array(value), str(value.device), _position_storage_pointer(value, torch))
                     for value in (ids.values(), ids.offsets(), positions.values(), positions.offsets())]
        max_length = max(lengths)
        expected_ids = np.zeros((2, max_length), dtype=np.int64)
        expected_pos = np.zeros((4, 2, max_length), dtype=np.int64)
        expected_mask = np.zeros((2, max_length), dtype=np.int64)
        for sample, length in enumerate(lengths):
            expected_ids[sample, :length] = ids_python[sample]
            expected_pos[:, sample, :length] = positions_python[sample]
            expected_mask[sample, :length] = 1
        expected_labels = np.roll(np.array(ids_python[0] + ids_python[1]), -1)
        for key, value in dict(use_remove_padding=False, use_fused_kernels=False, pad_token_id=0,
                               calculate_entropy=True, calculate_sum_pi_squared=True).items():
            tu.assign_non_tensor_data(data, key, value)
        for dtype, temperature in ((torch.float32, 1.0), (torch.float32, 0.7), (torch.float16, 1.0)):
            tolerance = 3e-5 if dtype == torch.float32 else 5e-3
            tu.assign_non_tensor_data(data, 'temperature', temperature)
            prepared, output_args = engine.prepare_model_inputs(data)
            for name, expected in [('input_ids', expected_ids), ('position_ids', expected_pos), ('attention_mask', expected_mask)]:
                if not np.array_equal(array(prepared[name]), expected):
                    raise AssertionError(('original full prepare input values/layout mismatch', name))
                physical(prepared[name])
            if not np.array_equal(array(output_args['input_ids_rmpad_rolled']), expected_labels):
                raise AssertionError('original full token-label shift/order changed')
            raw = np.array([(((sample * max_length + token) * vocab + v) % 19 - 9) / 8.
                            for sample in range(2) for token in range(max_length) for v in range(vocab)], dtype=np.float32).reshape(2, max_length, vocab)
            logits = torch.tensor(raw.tolist(), dtype=dtype, device=target_device, requires_grad=True)
            original_logits_before = array(logits)
            proof['stages'].append(dict(stage='complete_original_prepare_inputs_passed', logits_dtype=str(dtype), temperature=temperature, prepared_CUDA={name:physical(prepared[name])for name in('input_ids','position_ids','attention_mask')}))
            save()
            with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(dtype == torch.float16)):
                prepared_output = engine.prepare_model_outputs(CausalLMOutputWithPast(logits=logits), output_args, data, None)
            proof['stages'].append(dict(stage='complete_original_prepare_outputs_returned',logits_dtype=str(dtype),temperature=temperature,output_shapes={name:list(field.values().shape)for name,field in prepared_output.items()}))
            save()
            scaled = raw.astype(np.float64) / temperature
            scaled -= scaled.max(axis=-1, keepdims=True)
            probabilities = np.exp(scaled)
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            log_probabilities = np.log(probabilities)
            packed_probabilities = np.concatenate([probabilities[s, :length] for s, length in enumerate(lengths)])
            packed_log_probabilities = np.concatenate([log_probabilities[s, :length] for s, length in enumerate(lengths)])
            expected_log_probs = packed_log_probabilities[np.arange(sum(lengths)), expected_labels]
            expected_entropy = -(packed_probabilities * packed_log_probabilities).sum(axis=-1)
            expected_pi_squared = (packed_probabilities ** 2).sum(axis=-1)
            output_records = {}
            for name, expected in [('log_probs', expected_log_probs), ('entropy', expected_entropy), ('sum_pi_squared', expected_pi_squared)]:
                field = prepared_output[name]
                actual = array(field.values())
                np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)
                if array(field.offsets()).tolist() != [0, 244, 821]:
                    raise AssertionError('original output offsets changed')
                output_records[name] = dict(actual=digest(actual), max_abs_error=float(np.max(np.abs(actual - expected))),
                                            actual_CUDA=physical(field.values()))
            weights = np.array([((index % 7) - 3) / 4. for index in range(sum(lengths))], dtype=np.float32)
            w = torch.tensor(weights.tolist(), dtype=torch.float32, device=target_device)
            loss = torch.sum(prepared_output['log_probs'].values() * w)
            loss.backward()
            if logits.grad is None:
                raise AssertionError('original output logits gradient disconnected')
            actual_grad = array(logits.grad)
            expected_grad = np.zeros_like(raw, dtype=np.float64)
            packed_grad = -packed_probabilities
            packed_grad[np.arange(sum(lengths)), expected_labels] += 1.
            packed_grad *= weights[:, None] / temperature
            cursor = 0
            for sample, length in enumerate(lengths):
                expected_grad[sample, :length] = packed_grad[cursor:cursor+length]
                cursor += length
            np.testing.assert_allclose(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)
            if (not np.isfinite(actual_grad).all() or not np.count_nonzero(actual_grad)
                    or np.count_nonzero(actual_grad[0, lengths[0]:]) != 0):
                raise AssertionError('full logits VJP finite/nonzero/padded-zero contract failed')
            if not np.array_equal(array(logits), original_logits_before):
                raise AssertionError('original output method changed source logits values')
            for value, old, old_device, pointer in snapshots:
                if (not np.array_equal(array(value), old) or str(value.device) != old_device
                        or _position_storage_pointer(value, torch) != pointer):
                    raise AssertionError('original input/output field integration changed source buffers')
            from tq_output_probe import run_probe as tq_output_probe
            with torch.no_grad():
                transport_output = engine.prepare_model_outputs(
                    CausalLMOutputWithPast(logits=logits.detach()), output_args, data, None)
            transport_dict = tu.get_tensordict(tensor_dict=transport_output)
            if any(transport_dict[name] is not value for name, value in transport_output.items()):
                raise AssertionError('public TensorDict changed original Engine output field objects')
            network_contract = tq_output_probe(transport_dict, target_device, rank, expected_uuid,
                'dtype-' + str(dtype).removeprefix('torch.') + '-temp-' + str(temperature))
            proof['stages'].append(dict(stage='actual_original_Engine_output_TQ_network_passed',
                                        logits_dtype=str(dtype), temperature=temperature))
            save()
            proof['records'].append(dict(actual_TQ_output_network_contract=network_contract, temperature=temperature, logits_dtype=str(dtype), autocast_enabled=(dtype==torch.float16), assertion_atol=tolerance, assertion_rtol=tolerance, original_input_method_called=True,
                   original_output_method_called=True, token_lengths=list(lengths), channels=4,
                   input_ids=digest(expected_ids), padded_position_channels=digest(expected_pos),
                   input_offsets=digest(array(ids.offsets())), mask=digest(array(prepared['attention_mask'])),
                   shifted_labels=digest(expected_labels), outputs=output_records,
                   logits_gradient=digest(actual_grad), logits_gradient_CUDA=physical(logits.grad),
                   gradient_max_abs_error=float(np.max(np.abs(actual_grad - expected_grad))),
                   padding_gradient_nonzero=0, original_buffers_unchanged=True,
                   fallback_count=int(jt.core.backend_fallback_count())))
            save()
        after = int(jt.core.backend_fallback_count())
        if after != 0:
            raise RuntimeError('original engine fields generated fallback')
        proof.update(passed=True, fallback_before=before, fallback_after=after)
        save()
        return proof
    except BaseException as error:
        proof.update(error=repr(error), traceback=traceback.format_exc())
        save()
        raise


def run_network_probe(output, target_device, rank, expected_uuid):
    import numpy as np
    import torch
    import jittor as jt
    from tensordict import TensorDict
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine.fsdp import transformer_impl as original_engine
    from jittor_verl import jagged_engine_fields as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    from jittor_verl.jagged_positions import _position_storage_pointer
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    proof = dict(passed=False, rank=rank, source_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 scope='affected original Engine FP16 output -> public TensorDict -> real TQ full transport only; historical six-case VJP/positions/scaler/eager/tinyAdamW not rerun; no weights or model update credit', records=[], stages=[])
    def save():
        path.write_text(json.dumps(proof, indent=2) + '\n')
    def array(value):
        return np.asarray(value.detach().cpu().tolist())
    def digest(value):
        a = np.ascontiguousarray(value)
        return dict(shape=list(a.shape), dtype=str(a.dtype), sha256=hashlib.sha256(a.tobytes()).hexdigest())
    def physical(value):
        evidence = tensor_cuda_evidence(value)
        if (evidence['GPU_UUID'] != expected_uuid or evidence['pointer_memory_type'] != 2
                or not evidence['is_jittor_tensor']):
            raise AssertionError('prepared field is not on this actor actual allocated CUDA')
        return evidence
    try:
        if not torch.distributed.is_initialized() or not bridge.enabled():
            raise RuntimeError('original engine layout probe requires real initialized PG and enabled own bridge')
        before = int(jt.core.backend_fallback_count())
        if before or str(jt.introspection.policy.runtime.backend_fallback) != 'error':
            raise RuntimeError('layout probe requires actual fallback0/error policy')
        from jittor_verl import logprob_row_shapes
        from verl.utils import torch_functional
        row_function = torch_functional.logprobs_from_logits_v2
        if (not logprob_row_shapes.enabled() or getattr(row_function, '__wrapped__', None) is None
                or row_function.__globals__ is not vars(torch_functional)
                or tuple(cell.cell_contents for cell in (row_function.__closure__ or ())) != (logprob_row_shapes._normalize_row_reduction,)):
            raise RuntimeError('normal private row-shape hook not installed before actual engine probe')
        proof['row_normalizer_hook'] = dict(installed_by_normal_entry=True, original_function_source_SHA=hashlib.sha256(inspect.getsource(row_function.__wrapped__).encode()).hexdigest(), original_module_SHA=hashlib.sha256(Path(torch_functional.__file__).read_bytes()).hexdigest(), probe_did_not_patch=True)
        hook_records = []
        for name in ('prepare_model_inputs', 'prepare_model_outputs', 'forward_step'):
            replacement = getattr(original_engine.FSDPEngineWithLMHead, name)
            wrapped = getattr(replacement, '__wrapped__', None)
            cells = {} if replacement.__closure__ is None else dict(zip(replacement.__code__.co_freevars, (c.cell_contents for c in replacement.__closure__)))
            if (wrapped is None or replacement.__globals__ is not vars(original_engine)
                    or (name == 'prepare_model_inputs' and cells.get('_jittor_pad_field') is not bridge._padded_field)
                    or (name == 'prepare_model_outputs' and cells.get('_jittor_pack_rows') is not bridge._packed_rows)):
                raise RuntimeError('normal original engine consumer bridge not installed before probe: ' + name)
            hook_records.append(dict(method=name, owner=original_engine.FSDPEngineWithLMHead.__module__,
                                     wrapped_source_SHA=hashlib.sha256(inspect.getsource(wrapped).encode()).hexdigest(),
                                     original_globals=True, actual_closure_helpers=True))
        if hashlib.sha256(Path(original_engine.__file__).read_bytes()).hexdigest() != bridge.PINS[bridge.ENGINE]:
            raise RuntimeError('original full engine module changed')
        # Use the real original engine constructor/configs and real device mesh.
        # initialize() is deliberately not called: it would load model weights.
        model_path = os.environ['JITTOR_VERL_ENGINE_FIELDS_MODEL']
        model_config = original_engine.HFModelConfig(path=model_path, use_remove_padding=False,
                         override_config={'attn_implementation': 'eager'}, load_tokenizer=False)
        engine_config = original_engine.FSDPEngineConfig(strategy='fsdp2', fsdp_size=-1,
                         ulysses_sequence_parallel_size=1, use_torch_compile=False, pad_to_length=False,
                         entropy_checkpointing=False, model_dtype='fp16')
        engine = original_engine.FSDPEngineWithLMHead(model_config, engine_config,
                         original_engine.FSDPOptimizerConfig(), original_engine.CheckpointConfig())
        if type(engine) is not original_engine.FSDPEngineWithLMHead or hasattr(engine, 'module'):
            raise AssertionError('expected actual original uninitialized engine, without model weights')
        proof['original_engine'] = dict(class_name=type(engine).__qualname__, module=type(engine).__module__,
                          original_module_SHA=bridge.PINS[bridge.ENGINE], initialized=False,
                          weights_loaded=False, model_architectures=list(model_config.architectures),
                          use_remove_padding=False, use_fused_kernels=False, sequence_parallel_size=1,
                          original_constructor=True, hooks=hook_records)
        lengths = (244, 577)
        vocab = 8
        ids_python = [[(sample * 3 + token * 5 + 1) % vocab for token in range(length)]
                      for sample, length in enumerate(lengths)]
        positions_python = [[[sample * 1000000 + channel * 100000 + token for token in range(length)]
                             for channel in range(4)] for sample, length in enumerate(lengths)]
        ids_rows = [torch.tensor(row, dtype=torch.int64, device=target_device) for row in ids_python]
        position_rows = [torch.tensor(row, dtype=torch.int64, device=target_device) for row in positions_python]
        data = TensorDict(dict(input_ids=AsyncSimpleStorageManager._pack_field_values(ids_rows),
                              position_ids=AsyncSimpleStorageManager._pack_field_values(position_rows)), batch_size=[2])
        tu.maybe_fix_3d_position_ids(data)
        for key, value in dict(use_remove_padding=False, use_fused_kernels=False, pad_token_id=0,
                    calculate_entropy=True, calculate_sum_pi_squared=True, temperature=1.).items():
            tu.assign_non_tensor_data(data, key, value)
        prepared, output_args = engine.prepare_model_inputs(data)
        proof['stages'].append(dict(stage='affected_original_prepare_inputs_passed',
                actual_CUDA={name:physical(value) for name,value in prepared.items() if name in ('input_ids','position_ids','attention_mask')}))
        save()
        raw = np.array([(((sample * max(lengths) + token) * vocab + v) % 19 - 9) / 8.
                        for sample in range(2) for token in range(max(lengths)) for v in range(vocab)], dtype=np.float32).reshape(2, max(lengths), vocab)
        logits = torch.tensor(raw.tolist(), dtype=torch.float16, device=target_device, requires_grad=False)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
            fields = engine.prepare_model_outputs(CausalLMOutputWithPast(logits=logits), output_args, data, None)
        transport = tu.get_tensordict(tensor_dict=fields)
        if any(transport[name] is not value for name,value in fields.items()):
            raise AssertionError('public TensorDict changed original Engine output field objects')
        proof['actual_output_container'] = dict(original_type=type(fields).__module__+'.'+type(fields).__qualname__,
                wrapped_type=type(transport).__module__+'.'+type(transport).__qualname__, actual_batch_size=list(transport.batch_size),
                original_fields_same_objects=True, actual_output_fields=list(fields), logits=physical(logits))
        proof['stages'].append(dict(stage='affected_original_prepare_outputs_TensorDict_ready'))
        save()
        from tq_output_probe import run_probe as tq_output_probe
        network = tq_output_probe(transport, target_device, rank, expected_uuid, 'affected-float16-temp1')
        proof['records'].append(dict(logits_dtype=str(logits.dtype), temperature=1., actual_TQ_output_network_contract=network))
        proof['stages'].append(dict(stage='affected_original_Engine_output_TQ_network_passed'))
        after = int(jt.core.backend_fallback_count())
        if before or after: raise AssertionError('actual affected network probe fallback nonzero')
        proof.update(passed=True, fallback_before=before, fallback_after=after,
                historical_unmodified_gates_inherited_not_rerun=['six original Engine VJP cases','CPUposition/RoPE','jaggedLossMask','eagerMask','tinyAdamW','positionTransport'])
        save()
        return proof
    except BaseException as error:
        proof.update(error=repr(error), traceback=traceback.format_exc())
        save()
        raise
