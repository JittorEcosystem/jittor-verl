"""Real original Engine output -> public TQ controller/storage -> original input consumer.

Original codec intentionally stages tensor bytes on CPU. This is not GPU-zero-copy
transport or an optimizer/model-training qualification.
"""
import copy
import hashlib
import inspect
import os
from pathlib import Path

INTERFACE_SHA = '2706cf04c050a5fc60fef4549f0cc6daa11607f2cb880343cdeea30addd0698b'


def initialize_transport(creator):
    import ray
    import transfer_queue as tq
    from transfer_queue import interface
    from omegaconf import OmegaConf
    if hashlib.sha256(Path(interface.__file__).read_bytes()).hexdigest() != INTERFACE_SHA:
        raise RuntimeError('original public TQ initialization source changed')
    if creator:
        try:
            ray.get_actor('TransferQueueController', namespace='transfer_queue')
        except ValueError:
            pass
        else:
            raise RuntimeError('micro must own a new isolated TQ controller')
        conf = OmegaConf.create({'backend': {'storage_backend': 'SimpleStorage',
                    'SimpleStorage': {'num_data_storage_units': 1, 'total_storage_size': 16}},
                    'metrics': {'enabled': False}})
        tq.init(conf)
    else:
        ray.get_actor('TransferQueueController', namespace='transfer_queue')
        tq.init()
    client = tq.get_client()
    if type(client.storage_manager).__name__ != 'AsyncSimpleStorageManager':
        raise RuntimeError('actual TQ gate requires original real SimpleStorage')
    return dict(creator=creator, controller=str(ray.get_actor('TransferQueueController', namespace='transfer_queue')),
                storage_units=list(client.storage_manager.storage_unit_infos),
                original_interface_SHA=INTERFACE_SHA, public_init_called=True,
                scope='actual isolated public controller/storage; no network stub')


def close_transport():
    import transfer_queue as tq
    tq.close()
    return dict(public_close_called=True, owner_only=True)


def run_probe(output, target_device, rank, expected_uuid, case_name):
    import asyncio
    import numpy as np
    import torch
    import transfer_queue as tq
    import jittor as jt
    from tensordict import TensorDict
    from jittor.compat.torch import nested_tensor_type
    from jittor_verl import transfer_queue_tensors as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    from jittor_verl.jagged_positions import _position_storage_pointer
    from verl.utils import transferqueue_utils as original, tensordict_utils as tu
    from transfer_queue import metadata as original_metadata
    from transfer_queue.storage.managers import simple_storage_manager as manager_module
    nested = nested_tensor_type()
    def physical(value):
        result = tensor_cuda_evidence(value)
        if (result['pointer_memory_type'] != 2 or result['GPU_UUID'] != expected_uuid
                or not result['is_jittor_tensor']):
            raise AssertionError('TQ output gate tensor left its actual allocated CUDA')
        return result
    def array(value):
        name = str(value.dtype).removeprefix('torch.')
        result = np.asarray(value.detach().cpu().tolist(), dtype=np.dtype(name))
        if not np.isfinite(result).all(): raise AssertionError('nonfinite actual Engine output')
        return result
    def digest(value):
        return dict(shape=list(value.shape), dtype=str(value.dtype),
                    SHA256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
    # No manual patching: genuine entry-point installation must have done all 3.
    functions = [original._async_update_meta_with_output, original_metadata.extract_field_schema,
                 manager_module.AsyncSimpleStorageManager._select_by_positions]
    for fn in functions:
        if getattr(fn, '__wrapped__', None) is None:
            raise AssertionError('normal private TQ tensor hook was not installed')
    if functions[0].__globals__ is not vars(original):
        raise AssertionError('original updater globals were replaced')
    source = {}; snapshots = []
    for name, field in output.items():
        if not isinstance(field, nested): raise AssertionError('expected actual original Engine nested output')
        bridge._qualified_nested(field, torch)
        rows = list(field.unbind())
        selected = manager_module.AsyncSimpleStorageManager._select_by_positions(field, [1, 0, 1])
        if len(selected) != 3 or not all(isinstance(row, torch.Tensor) for row in selected):
            raise AssertionError('actual original select did not produce true frontend Tensor rows')
        for selected_row, index in zip(selected, [1, 0, 1]):
            np.testing.assert_array_equal(array(selected_row), array(rows[index]))
            if _position_storage_pointer(selected_row, torch) != _position_storage_pointer(rows[index], torch):
                raise AssertionError('public frontend projection did not preserve original row storage')
        source[name] = dict(rows=[array(row).copy() for row in rows],
                            dtype=str(rows[0].dtype).removeprefix('torch.'),
                            offsets=array(field.offsets()).tolist(),
                            source_CUDA=physical(field.values()),
                            selected_true_frontend=True)
        for value in (field.values(), field.offsets(), *rows):
            snapshots.append((value, array(value).copy(), str(value.device), _position_storage_pointer(value, torch)))
    stage_path = Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR']) / ('tq-output-stage-rank%d-pid%d.json' % (rank, os.getpid()))
    stage_report = dict(rank=rank, pid=os.getpid(), stages=[], scope='actual TQ output transport metadata only; no model update credit')
    def schema_snapshot(schema):
        records = {}
        for name, field in schema.items():
            shape = field.get('shape')
            if field.get('is_non_tensor') is False and shape is not None:
                if type(shape) is not tuple or any(type(dimension) is not int for dimension in shape):
                    raise AssertionError('actual tensor schema.shape is not plain tuple[int]')
            records[name] = dict(shape=shape, shape_python_type=type(shape).__module__+'.'+type(shape).__qualname__,
                dtype=str(field.get('dtype')), dtype_python_type=type(field.get('dtype')).__module__+'.'+type(field.get('dtype')).__qualname__,
                is_nested=field.get('is_nested'), is_non_tensor=field.get('is_non_tensor'),
                per_sample_shapes=field.get('per_sample_shapes'))
        return records
    def record_stage(stage, **fields):
        stage_report['stages'].append(dict(stage=stage, **fields))
        stage_path.parent.mkdir(parents=True,exist_ok=True)
        temporary=stage_path.with_suffix('.tmp');temporary.write_text(__import__('json').dumps(stage_report,indent=2)+'\n');temporary.replace(stage_path)
    schema = original_metadata.extract_field_schema(output)
    record_stage('actual_original_output_schema', field_schema=schema_snapshot(schema))
    for name, field in schema.items():
        if (field['is_non_tensor'] is not False or field['is_nested'] is not True
                or str(field['dtype']).removeprefix('torch.') != source[name]['dtype']
                or [tuple(x) for x in field['per_sample_shapes']] != [row.shape for row in source[name]['rows']]):
            raise AssertionError('real output schema incorrectly classified actual tensor values')
    negative = {}
    try:
        asyncio.run(original._async_update_meta_with_output.__wrapped__(output, None, 'before-original-type-gate'))
    except ValueError as error:
        if not str(error).startswith('Unsupported type '): raise
        negative['original_updater_error'] = str(error)
    else:
        raise AssertionError('source-qualified original updater did not reject canonical nested output')
    marker = {'case': case_name, 'rank': rank}
    # Metadata is separate; numeric tensors must not be smuggled into metadata.
    tu.assign_non_tensor_data(output, 'transport_marker', marker)
    client = tq.get_client()
    async def transfer():
        seed = TensorDict({'seed': torch.tensor([[rank * 10 + 1], [rank * 10 + 2]],
                                               dtype=torch.int64, device=target_device)}, batch_size=[2])
        partition = 'own-output-rank%d-pid%d-%s' % (rank, os.getpid(), case_name)
        meta = await client.async_put(data=seed, partition_id=partition)
        record_stage('actual_seed_put_returned', field_schema=schema_snapshot(meta.field_schema), field_names=list(meta.field_names))
        copy.deepcopy(meta.field_schema)
        meta.custom_meta = [{'seq_len': int(len(source['log_probs']['rows'][i])),
                             'probe_rank': rank, 'sample': i} for i in range(2)]
        tags_before = copy.deepcopy(meta.custom_meta)
        updated = await original._async_update_meta_with_output(output, meta, 'actual-original-Engine-output')
        if updated is not meta or updated.custom_meta != tags_before:
            raise AssertionError('original updater changed sample metadata identity/values')
        for name in source:
            actual = updated.field_schema[name]
            if (actual['is_non_tensor'] is not False or actual['is_nested'] is not True
                    or str(actual['dtype']).removeprefix('torch.') != source[name]['dtype']
                    or [tuple(x) for x in actual['per_sample_shapes']] != [r.shape for r in source[name]['rows']]):
                raise AssertionError('client.add_fields second schema path changed tensor classification')
        record_stage('actual_updated_output_metadata', field_schema=schema_snapshot(updated.field_schema), field_names=list(updated.field_names))
        # Original metadata must survive both its own deepcopy path and real Ray
        # return transport. No serializer registrations or replacement DTOs.
        import ray
        from transfer_queue.metadata import BatchMeta
        def snapshot_meta(value):
            return dict(global_indexes=list(value.global_indexes), partition_ids=list(value.partition_ids),
                field_names=list(value.field_names), field_schema=schema_snapshot(value.field_schema),
                production_status=value.production_status.tolist(), production_status_dtype=str(value.production_status.dtype),
                extra_info=copy.deepcopy(value.extra_info), custom_meta=copy.deepcopy(value.custom_meta), size=value.size)
        if type(updated) is not BatchMeta: raise AssertionError('expected actual original BatchMeta')
        before_meta = snapshot_meta(updated)
        copy.deepcopy(updated)
        reference = ray.put(updated)
        restored = ray.get(reference)
        if type(restored) is not BatchMeta or snapshot_meta(restored) != before_meta or snapshot_meta(updated) != before_meta:
            raise AssertionError('actual Ray metadata roundtrip changed schema/dtype/tags/order')
        del reference
        record_stage('actual_BatchMeta_Ray_roundtrip_passed', metadata=before_meta)
        permuted = restored.select_samples([1, 0])
        fields = list(permuted.field_names)
        units = list(client.storage_manager.storage_unit_infos)
        if len(units) != 1: raise AssertionError('real gate expected its declared one storage unit')
        raw_fields, raw = await client.storage_manager._get_from_single_storage_unit(
            permuted.global_indexes, fields, target_storage_unit=units[0])
        decoded = {}
        for name in source:
            rows = raw[name]
            if not all(isinstance(row, torch.Tensor) for row in rows):
                raise AssertionError('original wire decoder did not reconstruct actual frontend Tensor rows')
            for row, index in zip(rows, [1, 0]):
                np.testing.assert_array_equal(array(row), source[name]['rows'][index])
            decoded[name] = dict(actual_row_types=[type(row).__module__ + '.' + type(row).__qualname__ for row in rows],
                                 actual_row_devices=[str(row.device) for row in rows],
                                 rows=[digest(array(row)) for row in rows])
        # This is the actual original next-stage decorator's input consumer,
        # not a hand-built replacement TensorDict or serializer simulation.
        readback = await original._async_meta_to_realdata(permuted)
        if tu.get_non_tensor_data(readback, 'transport_marker', default=None) != marker:
            raise AssertionError('original input consumer lost real extra_info metadata')
        if permuted.custom_meta != [tags_before[1], tags_before[0]]:
            raise AssertionError('actual metadata sample permutation lost original tags')
        records = {}
        for name in source:
            field = readback[name]
            if not isinstance(field, nested): raise AssertionError('original pack did not rebuild canonical nested output')
            expected_rows = [source[name]['rows'][i] for i in [1, 0]]
            expected_offsets = [0, len(expected_rows[0]), sum(len(x) for x in expected_rows)]
            if array(field.offsets()).tolist() != expected_offsets:
                raise AssertionError('real wire/pack changed ragged prefix offsets')
            for actual, expected in zip(field.unbind(), expected_rows):
                np.testing.assert_array_equal(array(actual), expected)
                if str(actual.dtype).removeprefix('torch.') != source[name]['dtype']:
                    raise AssertionError('actual transport changed output dtype')
            records[name] = dict(decoded=decoded[name], offsets=expected_offsets,
                                 actual_packed_type=type(field).__module__ + '.' + type(field).__qualname__,
                                 reconstructed_row_hashes=[digest(array(row)) for row in field.unbind()])
        moved = readback.to(torch.device('cuda', torch.cuda.current_device()))
        for name in source:
            records[name]['moved_CUDA'] = physical(moved[name].values())
            for actual, index in zip(moved[name].unbind(), [1, 0]):
                np.testing.assert_array_equal(array(actual), source[name]['rows'][index])
        record_stage('actual_original_input_consumer_and_explicit_CUDA_passed', output_fields=list(records))
        return dict(actual_BatchMeta_Ray_roundtrip_passed=True, actual_schema_before_after=stage_report['stages'], fields=records, sample_order=[1, 0], custom_meta_preserved=True,
                    actual_controller_storage_network=True,
                    original_updater_called=True, original_input_consumer_called=True,
                    second_client_add_fields_schema_verified=True,
                    original_wire_CPU_staging=True, cross_wire_pointer_identity_claimed=False)
    result = asyncio.run(transfer())
    for value, before, device, pointer in snapshots:
        np.testing.assert_array_equal(array(value), before)
        if str(value.device) != device or _position_storage_pointer(value, torch) != pointer:
            raise AssertionError('TQ wire adaptation changed original source storage/device')
    if int(jt.core.backend_fallback_count()) != 0:
        raise AssertionError('TQ output transport generated mathematical backend fallback')
    result.update(passed=True, rank=rank, case=case_name, negative=negative,
                  original_source_buffers_unchanged=True, original_output_fields=list(source),
                  fallback_count=0, source_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='actual original Engine noGrad output fields and real TQ network; no GRPO model update credit')
    return result
