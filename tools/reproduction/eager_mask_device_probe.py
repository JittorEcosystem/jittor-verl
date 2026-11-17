"""Actual original HF eager mask before/after, no model weights or new math."""
import hashlib
import json
from pathlib import Path


def run_probe(output, device, rank, expected_uuid):
    import numpy as np
    import torch
    import jittor as jt
    from transformers import masking_utils as masks
    from jittor_verl import eager_mask_device as bridge
    from jittor_verl.cuda_evidence import tensor_cuda_evidence
    before_fallback = jt.core.backend_fallback_count()
    public_where = torch.where
    actual = masks.ALL_MASK_ATTENTION_FUNCTIONS['eager']
    if (not bridge.enabled() or actual is not masks.eager_mask
            or getattr(actual, '__wrapped__', None) is None
            or actual.__globals__ is not vars(masks)
            or tuple(c.cell_contents for c in (actual.__closure__ or ())) != (bridge._materialize_mask_scalar,)):
        raise RuntimeError('normal HF eager mask registry is not the installed owned consumer')
    original = actual.__wrapped__
    attention = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], device=device, dtype=torch.int64)
    source_attention = attention.detach().cpu().numpy().copy()
    records=[]
    for dtype in (torch.float16, torch.float32):
        kwargs=dict(batch_size=2, q_length=4, kv_length=4, attention_mask=attention,
                    dtype=dtype, device=device, use_vmap=False)
        failure=None
        unmodified_output=None
        try:
            unmodified_output=original(**kwargs)
            jt.sync_all()
        except jt.JittorError as error:
            if 'Expected all tensor inputs on the same backend and device' not in str(error):
                raise
            failure={'type':type(error).__name__,'message':'Expected all tensor inputs on the same backend and device'}
        # Separate diagnostic after the unmodified call; never alter its flags.
        native_scalar=jt.array(torch.finfo(dtype).min)
        default_scalar_metadata={'device':str(native_scalar.device),'dtype':str(native_scalar.dtype),
                                 'actual_torch_current_device':int(torch.cuda.current_device())}
        del native_scalar
        before_result=None
        if failure is None:
            original_physical=tensor_cuda_evidence(unmodified_output)
            original_value=unmodified_output.detach().cpu().numpy()
            before_result={'actual_CUDA':original_physical,'dtype':str(original_value.dtype),
                           'shape':list(original_value.shape),
                           'tensor_bytes_SHA256':hashlib.sha256(original_value.tobytes()).hexdigest()}
        # Only normal registry installation fixes the consumer; never patch here.
        result=masks.ALL_MASK_ATTENTION_FUNCTIONS['eager'](**kwargs)
        physical=tensor_cuda_evidence(result)
        value=result.detach().cpu().numpy()
        expected=np.empty((2,1,4,4),dtype=np.float16 if dtype==torch.float16 else np.float32)
        for b in range(2):
            for q in range(4):
                for k in range(4):
                    expected[b,0,q,k]=0.0 if k<=q and source_attention[b,k] else torch.finfo(dtype).min
        if before_result is not None:
            before_result.update(shape_matches_original_formula=original_value.shape==expected.shape,
                                 dtype_matches_requested=original_value.dtype==expected.dtype,
                                 values_equal_original_formula=bool(np.array_equal(original_value,expected)),
                                 physical_GPU_matches_requested=original_physical['GPU_UUID']==expected_uuid)
        if value.shape != expected.shape or value.dtype != expected.dtype or not np.array_equal(value,expected):
            raise AssertionError(('actual original HF mask values differ',str(dtype),value.shape,expected.shape))
        if physical['GPU_UUID']!=expected_uuid or jt.core.backend_fallback_count()!=before_fallback:
            raise AssertionError('actual mask CUDA placement/fallback changed')
        if not np.array_equal(attention.detach().cpu().numpy(),source_attention):
            raise AssertionError('original attention input changed')
        if torch.where is not public_where:
            raise AssertionError('public where identity changed')
        records.append({'dtype':str(dtype),'shape':list(value.shape),'before_error':failure,'before_succeeded':failure is None,
                        'before_result':before_result,'native_default_scalar_metadata':default_scalar_metadata,
                        'after_values_equal_original_formula':True,'after_tensor_bytes_SHA256':hashlib.sha256(value.tobytes()).hexdigest(),
                        'actual_CUDA':physical,'attention_unchanged':True,'public_where_identity_unchanged':True})
    report={'passed':True,'rank':rank,'records':records,
            'original_device_error_reproduced_any':any(r['before_error'] is not None for r in records),
            'before_scope':'natural perrank current context; success is recorded, not forced to fail; original full182160 error retained separately','actual_eager_registry_owned':True,
            'module_source_SHA256':bridge.MODULE_SHA256,'original_function_SHA256':bridge.FUNCTION_SHA256,
            'fallback_before':before_fallback,'fallback_after':jt.core.backend_fallback_count(),
            'scope':'small actual original HF masks only; no model weights, training, or parameter update credit'}
    Path(output).write_text(json.dumps(report,indent=2)+'\n')
    return report
