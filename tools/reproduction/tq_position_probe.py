"""Real TQ/TD position transport control for an already allocated process.

No model, fake framework, network service, policy update or source mutation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import traceback

_LENGTHS = (244, 577)


def _expected(sample, length):
    return [[sample * 1000000 + channel * 100000 + token
             for token in range(length)] for channel in range(4)]


def run_probe(output, device, *, wire_roundtrip=False, move_to=None):
    """Use the real normal environment; caller owns activation/JIT/GPU context."""
    import torch
    import jittor as jt
    from tensordict import TensorDict
    from tensordict.utils import LinkedList
    from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager
    from verl.utils import tensordict_utils as tu
    from jittor_verl import jagged_positions
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    proof = dict(passed=False, source_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 declared_device=str(device), lengths=list(_LENGTHS), channels=4,
                 wire_roundtrip=wire_roundtrip, move_to=move_to, stages=[],
                 scope='real tiny metadata transport only; no model training')
    def save():
        path.write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n')
    def values(tensor):
        return tensor.detach().cpu().tolist()
    def verify_rows(nested):
        actual = nested.unbind(0)
        if len(actual) != 2:
            raise AssertionError('incorrect actual row count')
        records = []
        for index, (row, length) in enumerate(zip(actual, _LENGTHS)):
            expected = _expected(index, length)
            observed = values(row)
            if observed != expected or list(row.shape) != [4, length]:
                raise AssertionError(('position values/channel order changed', index))
            records.append(dict(sample=index, shape=list(row.shape), dtype=str(row.dtype),
                                device=str(row.device), is_contiguous=jagged_positions._position_is_contiguous(row, torch),
                                all_integer_values_sha256=hashlib.sha256(json.dumps(observed).encode()).hexdigest()))
        return records
    try:
        before = jt.core.backend_fallback_count()
        if before != 0 or str(jt.introspection.policy.runtime.backend_fallback) != 'error':
            raise RuntimeError('probe requires real zero-fallback error policy')
        if getattr(tu.maybe_fix_3d_position_ids, '_jittor_verl_jagged_positions', None) != jagged_positions.POLICY:
            raise RuntimeError('actual original verl helper was not patched by its owned adapter')
        # Preserve the original [4,L] shape/value contract and record whether
        # this public slicing implementation actually retains a strided view.
        packed = torch.tensor([_expected(0, 244)[channel] + _expected(1, 577)[channel]
                               for channel in range(4)], dtype=torch.int64, device=device)
        if str(device).startswith('cuda'):
            proof['source_actual_CUDA'] = tensor_cuda_evidence(packed)
            if proof['source_actual_CUDA']['pointer_memory_type'] != 2:
                raise AssertionError('source position values are not actual CUDA memory')
        rows = [packed[:, :244], packed[:, 244:]]
        ids_rows = [torch.arange(length, dtype=torch.int64, device=device) for length in _LENGTHS]
        proof['source_row_layouts'] = [dict(shape=list(row.shape), stride=list(jagged_positions._position_stride(row, torch)),
                                          contiguous=jagged_positions._position_is_contiguous(row, torch), device=str(row.device)) for row in rows]
        proof['noncontiguous_source_views_observed'] = any(not jagged_positions._position_is_contiguous(row, torch) for row in rows)
        if wire_roundtrip:
            from transfer_queue.utils.zmq_utils import ZMQMessage, ZMQRequestType
            original = ZMQMessage.create(
                request_type=ZMQRequestType.PUT_DATA, sender_id='position-transport-control',
                body={'global_indexes': [0, 1], 'data': {'position_ids': rows, 'input_ids': ids_rows},
                      'data_parser': None})
            frames = original.serialize()
            decoded = ZMQMessage.deserialize(frames)
            rows = decoded.body['data']['position_ids']
            ids_rows = decoded.body['data']['input_ids']
            proof['stages'].append(dict(stage='original_TQ_wire_roundtrip', frame_count=len(frames),
                                        row_devices=[str(row.device) for row in rows]))
        row_pointers = [jagged_positions._position_storage_pointer(row, torch) for row in rows]
        originals = [values(row) for row in rows]
        # These are the unchanged actual TQ methods, including the known
        # dim0 jagged/strided failure and its honest NonTensorStack fallback.
        position_field = AsyncSimpleStorageManager._pack_field_values(rows)
        ids_field = AsyncSimpleStorageManager._pack_field_values(ids_rows)
        data = TensorDict({'position_ids': position_field, 'input_ids': ids_field}, batch_size=[2])
        transported = data['position_ids']
        if type(transported) is not LinkedList:
            raise AssertionError(('expected real TQ→TD LinkedList', type(transported).__name__))
        if not data['input_ids'].is_nested:
            raise AssertionError('actual TQ input_ids are not nested')
        proof['stages'].append(dict(stage='actual_TQ_pack_and_TD_read',
                                    raw_position_type=type(position_field).__module__ + '.' + type(position_field).__name__,
                                    read_position_type=type(transported).__module__ + '.' + type(transported).__name__,
                                    input_offsets=data['input_ids'].offsets().detach().cpu().tolist(),
                                    row_devices=[str(row.device) for row in rows]))
        original_ids = data['input_ids']
        original_offsets = original_ids.offsets()
        ids_offsets_pointer = jagged_positions._position_storage_pointer(original_offsets, torch)
        ids_values_pointer = jagged_positions._position_storage_pointer(original_ids.values(), torch)
        original_offsets_values = values(original_offsets)
        original_offsets_device = str(original_offsets.device)
        original_ids_values = values(original_ids.values())
        tu.maybe_fix_3d_position_ids(data)
        reconstructed = data['position_ids']  # Re-read through actual TensorDict.
        if type(reconstructed) is LinkedList or not reconstructed.is_nested:
            raise AssertionError('TD did not retain an actual reconstructed nested tensor')
        actual_ids = data['input_ids']
        actual_offsets_pointer = jagged_positions._position_storage_pointer(actual_ids.offsets(), torch)
        metadata_normalized = (actual_offsets_pointer != ids_offsets_pointer
                               or str(actual_ids.offsets().device) != original_offsets_device)
        if metadata_normalized:
            if (not wire_roundtrip or str(device) != 'cpu'
                    or str(actual_ids.values().device) != 'cpu'
                    or str(actual_ids.offsets().device) != 'cpu'):
                raise AssertionError('unexpected token metadata placement change')
        if (jagged_positions._position_storage_pointer(actual_ids.values(), torch) != ids_values_pointer
                or values(actual_ids.values()) != original_ids_values
                or values(actual_ids.offsets()) != original_offsets_values
                or jagged_positions._position_storage_pointer(original_offsets, torch) != ids_offsets_pointer
                or str(original_offsets.device) != original_offsets_device
                or values(original_offsets) != original_offsets_values):
            raise AssertionError('token metadata normalization changed original values or buffers')
        if jagged_positions._position_storage_pointer(reconstructed.offsets(), torch) != actual_offsets_pointer:
            raise AssertionError('reconstruction did not reuse the actual normalized token offsets')
        proof['token_metadata_normalization'] = dict(
            performed=metadata_normalized, original_offsets_device=original_offsets_device,
            normalized_offsets_device=str(actual_ids.offsets().device),
            original_offsets_pointer=ids_offsets_pointer,
            normalized_offsets_pointer=actual_offsets_pointer,
            original_values_shared=True, original_metadata_unchanged=True,
            offsets_values=original_offsets_values)
        if str(device).startswith('cuda') and not wire_roundtrip and not str(reconstructed.device).startswith('cuda'):
            raise AssertionError('direct CUDA position transport left the real device')
        proof['reconstructed_rows'] = verify_rows(reconstructed)
        proof['reconstructed_shape'] = [str(value) for value in reconstructed.shape]
        if [values(row) for row in rows] != originals or [jagged_positions._position_storage_pointer(row, torch) for row in rows] != row_pointers:
            raise AssertionError('normalization changed its original transport row buffers')
        proof['stages'].append(dict(stage='original_verl_validator_and_actual_TD_assignment',
                                    tensor_type=type(reconstructed).__module__ + '.' + type(reconstructed).__name__,
                                    real_nested=True, token_offsets_shared=True))
        if str(reconstructed.device).startswith('cuda'):
            proof['actual_CUDA'] = tensor_cuda_evidence(reconstructed.values())
            if proof['actual_CUDA']['pointer_memory_type'] != 2:
                raise AssertionError('CUDA values are not real device memory')
        if move_to is not None:
            # Exact public movement used by upstream FSDP forward_step line1552.
            moved = data.to(move_to)
            tu.maybe_fix_3d_position_ids(moved)
            proof['moved_rows'] = verify_rows(moved['position_ids'])
            proof['moved_offsets'] = moved['position_ids'].offsets().detach().cpu().tolist()
            if str(move_to).startswith('cuda'):
                if not str(moved['position_ids'].device).startswith('cuda'):
                    raise AssertionError('public TD move did not produce actual CUDA positions')
                proof['moved_actual_CUDA'] = tensor_cuda_evidence(moved['position_ids'].values())
                if proof['moved_actual_CUDA']['pointer_memory_type'] != 2:
                    raise AssertionError('moved positions are not actual CUDA values')
        after = jt.core.backend_fallback_count()
        if after != 0:
            raise RuntimeError('nonzero actual fallback counter')
        proof.update(passed=True, fallback_before=before, fallback_after=after,
                     metadata_CPU_scope=not str(device).startswith('cuda'))
        save()
        return proof
    except BaseException as error:
        proof.update(error=repr(error), traceback=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', required=True)
    parser.add_argument('--wire-roundtrip', action='store_true')
    parser.add_argument('--move-to')
    args = parser.parse_args()
    from jittor_verl.grpo_entry import prepare_worker
    prepare_worker()
    run_probe(args.output, args.device, wire_roundtrip=args.wire_roundtrip, move_to=args.move_to)
