"""Actual CUDA TensorDict/TQ notification wire qualification, no network stub."""

def validate_notification_roundtrip(parameter, expected_uuid, replica_rank):
    import hashlib
    import inspect
    import os
    from pathlib import Path
    import jittor as jt
    import torch
    from tensordict import TensorDict
    from transfer_queue.metadata import extract_field_schema
    from transfer_queue.storage.managers.base import StorageManager
    from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType
    from jittor_verl import transfer_queue_schema as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence

    owned = bridge._OWNED.get(StorageManager)
    if owned is None or StorageManager.notify_data_update is not owned[1]:
        raise RuntimeError('TQ notification bridge was not automatically installed by the real adapter registry')
    before = tensor_cuda_evidence(parameter)
    fallback_before = int(jt.core.backend_fallback_count())
    if before['GPU_UUID'] != expected_uuid or before['pointer_memory_type'] != 2:
        raise RuntimeError('TQ metadata probe input is not the original actual allocated GPU')
    if parameter.dtype != torch.float16:
        raise RuntimeError('TQ metadata qualification requires the existing actual FP16 Parameter')
    data = TensorDict({'actual_parameter': parameter.detach().unsqueeze(0)}, batch_size=[1])
    raw = extract_field_schema(data)
    nanoshapes = {name: type(field.get('shape')).__module__ + '.' + type(field.get('shape')).__qualname__
                  for name, field in raw.items()}
    if not any(value == 'jittor_core.NanoVector' for value in nanoshapes.values()):
        raise RuntimeError('actual raw TQ schema did not reproduce the NanoVector shape contract')
    indexes = [37 + replica_rank]
    custom = {indexes[0]: {'scope': 'actual CUDA metadata probe; no tensor payload in notification'}}
    def message(schema):
        return ZMQMessage.create(request_type=ZMQRequestType.NOTIFY_DATA_UPDATE,
            sender_id='actual-CUDA-probe-' + str(os.getpid()),
            body={'partition_id':'owned-CUDA-metadata-probe', 'global_indexes':indexes,
                  'field_schema':schema, 'custom_backend_meta':custom})
    try:
        message(raw).serialize()
    except TypeError as error:
        if 'NanoVector' not in str(error):
            raise
        original_error = repr(error)
    else:
        raise AssertionError('the original NanoVector notification unexpectedly serialized; requalify the fixture')
    normalized = bridge._schema_for_notification(raw)
    if set(normalized) != set(raw):
        raise AssertionError('notification field names changed')
    for name in raw:
        if set(normalized[name]) != set(raw[name]):
            raise AssertionError('notification field keys changed')
        for key in raw[name]:
            if key != 'shape' and normalized[name][key] is not raw[name][key]:
                raise AssertionError('notification changed an unrelated metadata object')
        if raw[name]['shape'] is not None:
            if type(normalized[name]['shape']) is not tuple or normalized[name]['shape'] != tuple(raw[name]['shape']):
                raise AssertionError('notification shape dimensions were changed')
    frames = message(normalized).serialize()
    decoded = ZMQMessage.deserialize(frames)
    body = decoded.body
    if body['global_indexes'] != indexes or body['custom_backend_meta'] != custom:
        raise AssertionError('notification changed actual indices/custom metadata')
    if set(body['field_schema']) != set(raw):
        raise AssertionError('notification wire lost fields')
    shapes = {}
    for name, field in normalized.items():
        received = body['field_schema'][name]
        if tuple(received['shape']) != tuple(field['shape']):
            raise AssertionError('notification wire changed dimension values')
        if received['dtype'] != field['dtype']:
            raise AssertionError('notification wire changed tensor dtype')
        for key in ('is_nested', 'is_non_tensor'):
            if key in field and received[key] != field[key]:
                raise AssertionError('notification wire changed ' + key)
        shapes[name] = {'raw_type':nanoshapes[name], 'dimensions':list(raw[name]['shape']),
                        'normalized_type':'builtins.tuple',
                        'decoded_type':type(received['shape']).__module__+'.'+type(received['shape']).__qualname__,
                        'dtype_before':str(field['dtype']), 'dtype_after':str(received['dtype'])}
    after = tensor_cuda_evidence(parameter)
    fallback_after = int(jt.core.backend_fallback_count())
    if before['pointer'] != after['pointer'] or before['GPU_UUID'] != after['GPU_UUID'] or before['tensor_dtype'] != after['tensor_dtype']:
        raise AssertionError('metadata qualification changed the original Parameter storage/device/dtype')
    if fallback_before != fallback_after or fallback_after != 0:
        raise AssertionError('metadata qualification incurred backend fallback')
    source = Path(inspect.getsourcefile(extract_field_schema))
    return {'passed':True, 'scope':'actual existing CUDA FP16 Parameter -> original TQ schema -> original notification codec; no network or model-training claim',
            'original_raw_serialization_error':original_error,
            'automatic_private_notification_bridge_installed':True,
            'metadata_dimensions_preserved':True, 'tensor_data_device_dtype_unchanged':True,
            'original_extract_module_SHA':hashlib.sha256(source.read_bytes()).hexdigest(),
            'shape_records':shapes, 'wire_frames':len(frames),
            'CUDA_before':before, 'CUDA_after':after,
            'fallback_before':fallback_before,'fallback_after':fallback_after}
