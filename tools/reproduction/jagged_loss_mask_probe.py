"""Real original TQ jagged loss-mask token-count control; no model credit."""
from pathlib import Path
import hashlib,json,traceback


def run_probe(output,target_device,rank,expected_uuid):
    import torch
    import jittor as jt
    from transfer_queue.storage.managers.simple_storage_manager import AsyncSimpleStorageManager
    from jittor.compat.torch import nested_tensor_type
    from verl.utils.device import get_device_id
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    from jittor_verl.jagged_positions import _position_storage_pointer
    # The exact helper import is finalized with its normal source freeze.
    from jittor_verl.jagged_loss_mask import _loss_mask_sum
    from jittor_verl import jagged_loss_mask
    import importlib
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    proof={'passed':False,'rank':rank,'target_device':str(target_device),
           'source_SHA':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'expected_UUID':expected_uuid,
           'scope':'tiny real TQ mask token-count and original NCCL only; not whole-model training',
           'records':[]}
    def save():path.write_text(json.dumps(proof,indent=2)+'\n')
    try:
        if not torch.distributed.is_initialized():raise RuntimeError('loss-mask collective probe requires an already initialized real process group')
        if not jagged_loss_mask.enabled():raise RuntimeError('actual worker did not receive explicit private loss-mask policy')
        engine_module=importlib.import_module(jagged_loss_mask.MODULE)
        replacement=engine_module.FSDPEngine.forward_backward_batch
        original=getattr(replacement,'__wrapped__',None)
        cells=() if replacement.__closure__ is None else tuple(cell.cell_contents for cell in replacement.__closure__)
        if (cells!=(_loss_mask_sum,) or replacement.__globals__ is not vars(engine_module) or original is None):
            raise RuntimeError('required original engine hook was not installed by normal registration')
        original_source=jagged_loss_mask._verified_original(engine_module,original)
        proof['normal_engine_hook']={'installed_before_probe':True,'engine_source_SHA':hashlib.sha256(original_source).hexdigest(),
             'original_globals_preserved':True,'helper_closure_identity':True,'probe_did_not_patch_engine':True}
        before=int(jt.core.backend_fallback_count())
        if before!=0 or str(jt.introspection.policy.runtime.backend_fallback)!='error':raise RuntimeError('real fallback0/error required')
        for declared in (str(target_device),'cpu'):
            for dtype in (torch.bool,torch.uint8,torch.int64,torch.float32):
                raw=[[0]*58+[1]*512,[0]*65+[1]*(512-rank)+[0]*rank]
                originals=[torch.tensor(row,dtype=dtype,device=declared) for row in raw]
                mask=AsyncSimpleStorageManager._pack_field_values(originals)
                if type(mask) is not nested_tensor_type():raise TypeError('original TQ mask did not retain canonical nested type')
                vals,offsets=mask.values(),mask.offsets()
                snapshots={'values':vals.detach().cpu().tolist(),'offsets':offsets.detach().cpu().tolist(),
                           'value_pointer':_position_storage_pointer(vals,torch),'offset_pointer':_position_storage_pointer(offsets,torch),
                           'values_device':str(vals.device),'offsets_device':str(offsets.device)}
                if snapshots['values']!=raw[0]+raw[1] or snapshots['offsets']!=[0,570,1147]:raise AssertionError('original mask transport changed values or lengths')
                try:mask.sum()
                except AttributeError as error:
                    if 'sum' not in str(error):raise
                    old_error=repr(error)
                else:raise AssertionError('expected recorded official Nested.sum gap changed')
                calls=[]
                def get_device():
                    actual=get_device_id();calls.append(actual);return actual
                result=_loss_mask_sum(mask,torch,get_device)
                if len(calls)!=1 or type(calls[0]) is not int:raise AssertionError(('original target getter must return actual bare CUDA ordinal exactly once',calls))
                expected_dtype=torch.float32 if dtype==torch.float32 else torch.int64
                if result.dtype!=expected_dtype:raise AssertionError(('public default sum promotion',str(dtype),str(result.dtype)))
                local=int(result.item());expected=sum(sum(row)for row in raw)
                if local!=expected:raise AssertionError(('true local mask total mismatch',local,expected))
                physical=tensor_cuda_evidence(result)
                if (physical['pointer_memory_type']!=2 or not physical['is_jittor_tensor']
                    or physical['GPU_UUID']!=expected_uuid or physical['pointer_device_ordinal']!=calls[0]):raise AssertionError('sum must be actual allocated CUDA on original device getter')
                torch.distributed.all_reduce(result,op=torch.distributed.ReduceOp.SUM)
                global_total=int(result.item());expected_global=2047
                physical_after=tensor_cuda_evidence(result)
                if any(physical_after[k]!=physical[k] for k in ('pointer','GPU_UUID','pointer_device_ordinal')):raise AssertionError('original NCCL changed result storage placement')
                if global_total!=expected_global:raise AssertionError(('true original collective sum mismatch',global_total,expected_global))
                if (vals.detach().cpu().tolist()!=snapshots['values'] or offsets.detach().cpu().tolist()!=snapshots['offsets']
                    or _position_storage_pointer(vals,torch)!=snapshots['value_pointer']
                    or _position_storage_pointer(offsets,torch)!=snapshots['offset_pointer']
                    or str(vals.device)!=snapshots['values_device'] or str(offsets.device)!=snapshots['offsets_device']):
                    raise AssertionError('token-count integration modified original mask transport storage')
                proof['records'].append({'declared_device':declared,'input_dtype':str(dtype),'result_dtype':str(result.dtype),
                      'real_values_device':snapshots['values_device'],'real_offsets_device':snapshots['offsets_device'],
                      'old_original_sum_error':old_error,'expected_local':expected,'actual_local':local,
                      'expected_global':expected_global,'actual_global':global_total,'mask_unchanged':True,'target_getter_calls':len(calls),'actual_original_target':calls[0],
                      'actual_CUDA':physical,'actual_CUDA_after_original_NCCL':physical_after,'fallback_count':int(jt.core.backend_fallback_count())})
                save()
        dense=torch.tensor([0,1,1,0],dtype=torch.int64,device=target_device)
        dense_result=_loss_mask_sum(dense,torch,get_device_id)
        if int(dense_result.item())!=2:raise AssertionError('unchanged dense original path')
        proof['dense_original_path']={'actual_sum':int(dense_result.item()),'actual_CUDA':tensor_cuda_evidence(dense_result)}
        after=int(jt.core.backend_fallback_count())
        if after!=0:raise RuntimeError('real fallback counter must stay0')
        proof.update(passed=True,fallback_before=before,fallback_after=after);save();return proof
    except BaseException as error:
        proof.update(error=repr(error),traceback=traceback.format_exc());save();raise
